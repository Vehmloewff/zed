use anyhow::{Context as _, Result, anyhow, bail};
use base64::Engine as _;
use collections::BTreeMap;
use context_server::oauth::{
    OAuthCallback, PkceChallenge, generate_pkce_challenge, start_callback_server,
};
use credentials_provider::CredentialsProvider;
use futures::{AsyncBufReadExt, AsyncReadExt, FutureExt, StreamExt, future::BoxFuture};
use gpui::{AnyView, App, AsyncApp, Context, Entity, Task, Window};
use http_client::{AsyncBody, HttpClient, Method, Request as HttpRequest, http::StatusCode};
use language_model::{
    AuthenticateError, IconOrSvg, LanguageModel, LanguageModelCompletionError,
    LanguageModelCompletionEvent, LanguageModelId, LanguageModelName, LanguageModelProvider,
    LanguageModelProviderId, LanguageModelProviderName, LanguageModelProviderState,
    LanguageModelRequest, LanguageModelToolChoice, OPEN_AI_PROVIDER_ID, OPEN_AI_PROVIDER_NAME,
    RateLimiter,
};
use open_ai::{
    RequestError,
    responses::{Request as ResponseRequest, StreamEvent as ResponsesStreamEvent},
};
use serde::{Deserialize, Serialize};
use settings::SettingsStore;
use std::{
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use strum::IntoEnumIterator;
use ui::{Button, ButtonLink, ConfiguredApiCard, List, ListBulletItem, prelude::*};
use url::Url;
use util::ResultExt;

use crate::provider::open_ai::{OpenAiResponseEventMapper, into_open_ai_response};

const PROVIDER_ID: LanguageModelProviderId = LanguageModelProviderId::new("chatgpt_plus_pro");
const PROVIDER_NAME: LanguageModelProviderName =
    LanguageModelProviderName::new("ChatGPT Subscription");

const OAUTH_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
const AUTHORIZE_URL: &str = "https://auth.openai.com/oauth/authorize";
const TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
const CODEX_API_URL: &str = "https://chatgpt.com/backend-api";
const OAUTH_SCOPE: &str = "openid profile email offline_access";
const JWT_AUTH_CLAIM: &str = "https://api.openai.com/auth";
const KEYCHAIN_URL: &str = "https://chatgpt.com/backend-api/codex-subscription";

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StoredSession {
    access_token: String,
    refresh_token: String,
    expires_at_unix_seconds: Option<u64>,
    account_id: String,
}

impl StoredSession {
    fn is_expired(&self) -> bool {
        let Some(expires_at_unix_seconds) = self.expires_at_unix_seconds else {
            return false;
        };

        let expires_at = UNIX_EPOCH + Duration::from_secs(expires_at_unix_seconds);
        let refresh_skew = Duration::from_secs(60);
        SystemTime::now() + refresh_skew >= expires_at
    }

    fn access_token(&self) -> &str {
        &self.access_token
    }

    fn account_id(&self) -> &str {
        &self.account_id
    }
}

#[derive(Deserialize)]
struct OAuthTokenResponse {
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default)]
    expires_in: Option<u64>,
}

#[derive(Deserialize)]
struct CodexErrorEnvelope {
    error: Option<CodexErrorBody>,
}

#[derive(Deserialize)]
struct CodexErrorBody {
    code: Option<String>,
    #[allow(dead_code)]
    r#type: Option<String>,
    message: Option<String>,
    plan_type: Option<String>,
    resets_at: Option<u64>,
}

pub struct ChatGptPlusProLanguageModelProvider {
    http_client: Arc<dyn HttpClient>,
    state: Entity<State>,
}

pub struct State {
    session: Option<StoredSession>,
    credentials_provider: Arc<dyn CredentialsProvider>,
    load_task: Option<futures::future::Shared<Task<()>>>,
}

impl State {
    fn is_authenticated(&self) -> bool {
        self.session.is_some()
    }

    fn authenticate(&mut self, cx: &mut Context<Self>) -> Task<Result<(), AuthenticateError>> {
        if self.session.is_some() {
            return Task::ready(Ok(()));
        }

        if let Some(load_task) = &self.load_task {
            let task = load_task.clone();
            return cx.spawn(async move |this, cx| {
                task.await;
                this.update(cx, |this, _| {
                    if this.session.is_some() {
                        Ok(())
                    } else {
                        Err(AuthenticateError::CredentialsNotFound)
                    }
                })?
            });
        }

        let credentials_provider = self.credentials_provider.clone();
        let load_task = cx
            .spawn(async move |this, cx| {
                let session = load_session_from_keychain(credentials_provider.as_ref(), cx).await;
                this.update(cx, |this, cx| {
                    if let Ok(session) = session {
                        this.session = session;
                    }
                    this.load_task = None;
                    cx.notify();
                })
                .log_err();
            })
            .shared();

        self.load_task = Some(load_task.clone());
        cx.notify();

        cx.spawn(async move |this, cx| {
            load_task.await;
            this.update(cx, |this, _| {
                if this.session.is_some() {
                    Ok(())
                } else {
                    Err(AuthenticateError::CredentialsNotFound)
                }
            })?
        })
    }

    fn reset(&mut self, cx: &mut Context<Self>) -> Task<Result<()>> {
        let credentials_provider = self.credentials_provider.clone();
        cx.spawn(async move |this, cx| {
            credentials_provider
                .delete_credentials(KEYCHAIN_URL, cx)
                .await
                .context("failed to delete ChatGPT credentials from system keychain")?;

            this.update(cx, |this, cx| {
                this.session = None;
                this.load_task = None;
                cx.notify();
            })?;
            Ok(())
        })
    }

    fn begin_login(
        &mut self,
        http_client: Arc<dyn HttpClient>,
        cx: &mut Context<Self>,
    ) -> Task<Result<()>> {
        let credentials_provider = self.credentials_provider.clone();

        cx.spawn(async move |this, cx| {
            let session = perform_oauth_login(http_client, cx.clone()).await?;
            persist_session(credentials_provider.as_ref(), &session, cx).await?;

            this.update(cx, |this, cx| {
                this.session = Some(session);
                this.load_task = None;
                cx.notify();
            })?;

            Ok(())
        })
    }

    fn fresh_session(
        &mut self,
        http_client: Arc<dyn HttpClient>,
        cx: &mut Context<Self>,
    ) -> Task<Result<StoredSession>> {
        if let Some(session) = self.session.clone()
            && !session.is_expired()
        {
            return Task::ready(Ok(session));
        }

        let Some(session) = self.session.clone() else {
            return Task::ready(Err(anyhow!("not authenticated")));
        };

        let credentials_provider = self.credentials_provider.clone();
        cx.spawn(async move |this, cx| {
            let refreshed = refresh_session(http_client, session).await?;
            persist_session(credentials_provider.as_ref(), &refreshed, cx).await?;

            this.update(cx, |this, cx| {
                this.session = Some(refreshed.clone());
                cx.notify();
            })?;

            Ok(refreshed)
        })
    }
}

impl ChatGptPlusProLanguageModelProvider {
    pub fn new(
        http_client: Arc<dyn HttpClient>,
        credentials_provider: Arc<dyn CredentialsProvider>,
        cx: &mut App,
    ) -> Self {
        let state = cx.new(|cx| {
            cx.observe_global::<SettingsStore>(|_, cx| {
                cx.notify();
            })
            .detach();

            State {
                session: None,
                credentials_provider,
                load_task: None,
            }
        });

        Self { http_client, state }
    }

    fn create_language_model(&self, model: open_ai::Model) -> Arc<dyn LanguageModel> {
        Arc::new(ChatGptPlusProLanguageModel {
            id: LanguageModelId::from(model.id().to_string()),
            model,
            state: self.state.clone(),
            http_client: self.http_client.clone(),
            request_limiter: RateLimiter::new(4),
        })
    }
}

impl LanguageModelProviderState for ChatGptPlusProLanguageModelProvider {
    type ObservableEntity = State;

    fn observable_entity(&self) -> Option<Entity<Self::ObservableEntity>> {
        Some(self.state.clone())
    }
}

impl LanguageModelProvider for ChatGptPlusProLanguageModelProvider {
    fn id(&self) -> LanguageModelProviderId {
        PROVIDER_ID
    }

    fn name(&self) -> LanguageModelProviderName {
        PROVIDER_NAME
    }

    fn icon(&self) -> IconOrSvg {
        IconOrSvg::Icon(IconName::AiOpenAi)
    }

    fn default_model(&self, _cx: &App) -> Option<Arc<dyn LanguageModel>> {
        Some(self.create_language_model(open_ai::Model::FivePointFourPro))
    }

    fn default_fast_model(&self, _cx: &App) -> Option<Arc<dyn LanguageModel>> {
        Some(self.create_language_model(open_ai::Model::FiveMini))
    }

    fn recommended_models(&self, _cx: &App) -> Vec<Arc<dyn LanguageModel>> {
        [
            open_ai::Model::FivePointFourPro,
            open_ai::Model::FiveMini,
            open_ai::Model::FivePointThreeCodex,
            open_ai::Model::O3,
        ]
        .into_iter()
        .map(|model| self.create_language_model(model))
        .collect()
    }

    fn provided_models(&self, _cx: &App) -> Vec<Arc<dyn LanguageModel>> {
        let mut models = BTreeMap::default();

        for model in open_ai::Model::iter() {
            if !matches!(model, open_ai::Model::Custom { .. }) {
                models.insert(model.id().to_string(), model);
            }
        }

        models
            .into_values()
            .map(|model| self.create_language_model(model))
            .collect()
    }

    fn is_authenticated(&self, cx: &App) -> bool {
        self.state.read(cx).is_authenticated()
    }

    fn authenticate(&self, cx: &mut App) -> Task<Result<(), AuthenticateError>> {
        self.state.update(cx, |state, cx| state.authenticate(cx))
    }

    fn configuration_view(
        &self,
        _target_agent: language_model::ConfigurationViewTargetAgent,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyView {
        cx.new(|cx| {
            ConfigurationView::new(self.state.clone(), self.http_client.clone(), window, cx)
        })
        .into()
    }

    fn reset_credentials(&self, cx: &mut App) -> Task<Result<()>> {
        self.state.update(cx, |state, cx| state.reset(cx))
    }
}

pub struct ChatGptPlusProLanguageModel {
    id: LanguageModelId,
    model: open_ai::Model,
    state: Entity<State>,
    http_client: Arc<dyn HttpClient>,
    request_limiter: RateLimiter,
}

impl ChatGptPlusProLanguageModel {
    fn stream_codex_response(
        &self,
        request: ResponseRequest,
        cx: &AsyncApp,
    ) -> BoxFuture<
        'static,
        Result<
            futures::stream::BoxStream<'static, Result<ResponsesStreamEvent>>,
            LanguageModelCompletionError,
        >,
    > {
        let http_client = self.http_client.clone();
        let state = self.state.clone();

        let future = cx.spawn(async move |cx| {
            let session_task =
                state.update(cx, |state, cx| state.fresh_session(http_client.clone(), cx));
            let session = session_task.await?;

            stream_codex_response(http_client.as_ref(), &session, request)
                .await
                .map_err(LanguageModelCompletionError::from)
        });

        let limited = self
            .request_limiter
            .stream(async move { Ok(future.await?) });

        async move { Ok(limited.await?.boxed()) }.boxed()
    }
}

impl LanguageModel for ChatGptPlusProLanguageModel {
    fn id(&self) -> LanguageModelId {
        self.id.clone()
    }

    fn name(&self) -> LanguageModelName {
        LanguageModelName::from(self.model.display_name().to_string())
    }

    fn provider_id(&self) -> LanguageModelProviderId {
        PROVIDER_ID
    }

    fn provider_name(&self) -> LanguageModelProviderName {
        PROVIDER_NAME
    }

    fn upstream_provider_id(&self) -> LanguageModelProviderId {
        OPEN_AI_PROVIDER_ID
    }

    fn upstream_provider_name(&self) -> LanguageModelProviderName {
        OPEN_AI_PROVIDER_NAME
    }

    fn supports_tools(&self) -> bool {
        true
    }

    fn supports_images(&self) -> bool {
        use open_ai::Model;
        match &self.model {
            Model::FourOmniMini
            | Model::FourPointOneNano
            | Model::Five
            | Model::FiveCodex
            | Model::FiveMini
            | Model::FiveNano
            | Model::FivePointOne
            | Model::FivePointTwo
            | Model::FivePointTwoCodex
            | Model::FivePointThreeCodex
            | Model::FivePointFour
            | Model::FivePointFourPro
            | Model::O1
            | Model::O3 => true,
            Model::ThreePointFiveTurbo
            | Model::Four
            | Model::FourTurbo
            | Model::O3Mini
            | Model::Custom { .. } => false,
        }
    }

    fn supports_tool_choice(&self, choice: LanguageModelToolChoice) -> bool {
        match choice {
            LanguageModelToolChoice::Auto
            | LanguageModelToolChoice::Any
            | LanguageModelToolChoice::None => true,
        }
    }

    fn supports_streaming_tools(&self) -> bool {
        true
    }

    fn supports_thinking(&self) -> bool {
        self.model.reasoning_effort().is_some()
    }

    fn supports_split_token_display(&self) -> bool {
        true
    }

    fn telemetry_id(&self) -> String {
        format!("chatgpt_plus_pro/{}", self.model.id())
    }

    fn max_token_count(&self) -> u64 {
        self.model.max_token_count()
    }

    fn max_output_tokens(&self) -> Option<u64> {
        self.model.max_output_tokens()
    }

    fn api_key(&self, cx: &App) -> Option<String> {
        self.state.read_with(cx, |state, _| {
            state
                .session
                .as_ref()
                .map(|session| session.access_token().to_string())
        })
    }

    fn stream_completion(
        &self,
        request: LanguageModelRequest,
        cx: &AsyncApp,
    ) -> BoxFuture<
        'static,
        Result<
            futures::stream::BoxStream<
                'static,
                Result<LanguageModelCompletionEvent, LanguageModelCompletionError>,
            >,
            LanguageModelCompletionError,
        >,
    > {
        let request = into_open_ai_response(
            request,
            self.model.id(),
            self.model.supports_parallel_tool_calls(),
            self.model.supports_prompt_cache_key(),
            self.max_output_tokens(),
            self.model.reasoning_effort(),
        );
        let responses = self.stream_codex_response(request, cx);

        async move {
            let mapper = OpenAiResponseEventMapper::new();
            Ok(mapper.map_stream(responses.await?).boxed())
        }
        .boxed()
    }
}

struct ConfigurationView {
    state: Entity<State>,
    http_client: Arc<dyn HttpClient>,
    load_credentials_task: Option<Task<()>>,
}

impl ConfigurationView {
    fn new(
        state: Entity<State>,
        http_client: Arc<dyn HttpClient>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        cx.observe(&state, |_, _, cx| {
            cx.notify();
        })
        .detach();

        let load_credentials_task = Some(cx.spawn_in(window, {
            let state = state.clone();
            async move |this, cx| {
                let task = state.update(cx, |state, cx| state.authenticate(cx));
                let _ = task.await;
                this.update(cx, |this, cx| {
                    this.load_credentials_task = None;
                    cx.notify();
                })
                .log_err();
            }
        }));

        Self {
            state,
            http_client,
            load_credentials_task,
        }
    }

    fn sign_in(&mut self, _event: &menu::Confirm, window: &mut Window, cx: &mut Context<Self>) {
        let state = self.state.clone();
        let http_client = self.http_client.clone();

        cx.spawn_in(window, async move |_, cx| {
            state
                .update(cx, |state, cx| state.begin_login(http_client, cx))
                .await
        })
        .detach_and_log_err(cx);
    }

    fn sign_out(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let state = self.state.clone();
        cx.spawn_in(window, async move |_, cx| {
            state.update(cx, |state, cx| state.reset(cx)).await
        })
        .detach_and_log_err(cx);
    }
}

impl Render for ConfigurationView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.load_credentials_task.is_some() {
            return div().child(Label::new("Loading credentials…")).into_any();
        }

        let session = self.state.read(cx).session.clone();

        if let Some(session) = session {
            let label = format!("Signed in to ChatGPT account {}", session.account_id());
            return v_flex()
                .gap_2()
                .child(
                    ConfiguredApiCard::new(label)
                        .on_click(cx.listener(|this, _, window, cx| this.sign_out(window, cx))),
                )
                .child(
                    Label::new(
                        "This provider uses your ChatGPT subscription through OpenAI Codex OAuth.",
                    )
                    .size(LabelSize::Small)
                    .color(Color::Muted),
                )
                .into_any();
        }

        v_flex()
            .gap_2()
            .on_action(cx.listener(Self::sign_in))
            .child(Label::new(
                "To use Zed's agent with a ChatGPT subscription, sign in with your ChatGPT account.",
            ))
            .child(
                List::new()
                    .child(
                        ListBulletItem::new("")
                            .child(Label::new("You must have an active"))
                            .child(ButtonLink::new("ChatGPT subscription", "https://chatgpt.com/")),
                    )
                    .child(ListBulletItem::new(
                        "Zed will open your browser and complete a secure OAuth sign-in flow",
                    ))
                    .child(ListBulletItem::new(
                        "Your access and refresh tokens are stored in the system keychain",
                    )),
            )
            .child(
                Button::new("sign_in_chatgpt_plus_pro", "Sign In with ChatGPT")
                    .start_icon(
                        Icon::new(IconName::AiOpenAi)
                            .size(IconSize::Small)
                            .color(Color::Muted),
                    )
                    .full_width()
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.sign_in(&menu::Confirm, window, cx)
                    })),
            )
            .child(
                Label::new(
                    "For production or team usage, prefer the standard OpenAI API provider with an API key.",
                )
                .size(LabelSize::Small)
                .color(Color::Muted),
            )
            .into_any()
    }
}

async fn load_session_from_keychain(
    credentials_provider: &dyn CredentialsProvider,
    cx: &AsyncApp,
) -> Result<Option<StoredSession>> {
    let Some((_, bytes)) = credentials_provider
        .read_credentials(KEYCHAIN_URL, cx)
        .await
        .context("failed to read ChatGPT credentials from system keychain")?
    else {
        return Ok(None);
    };

    let text = std::str::from_utf8(&bytes).context("stored ChatGPT session is not valid UTF-8")?;
    let session: StoredSession =
        serde_json::from_str(text).context("failed to parse stored ChatGPT session")?;
    Ok(Some(session))
}

async fn persist_session(
    credentials_provider: &dyn CredentialsProvider,
    session: &StoredSession,
    cx: &AsyncApp,
) -> Result<()> {
    let serialized = serde_json::to_vec(session).context("failed to serialize ChatGPT session")?;
    credentials_provider
        .write_credentials(KEYCHAIN_URL, session.account_id(), &serialized, cx)
        .await
        .context("failed to persist ChatGPT credentials to system keychain")
}

async fn perform_oauth_login(
    http_client: Arc<dyn HttpClient>,
    cx: AsyncApp,
) -> Result<StoredSession> {
    let pkce = generate_pkce_challenge();
    let state = random_state();
    let (redirect_uri, callback_rx) = start_callback_server().await?;
    let authorization_url = build_authorization_url(&redirect_uri, &pkce, &state)?;

    cx.update(|cx| {
        cx.open_url(authorization_url.as_str());
    });

    let callback = callback_rx
        .await
        .map_err(|_| anyhow!("OAuth callback listener was cancelled"))??;

    if callback.state != state {
        bail!("OAuth state mismatch");
    }

    exchange_authorization_code(http_client.as_ref(), &callback, &redirect_uri, &pkce).await
}

fn build_authorization_url(redirect_uri: &str, pkce: &PkceChallenge, state: &str) -> Result<Url> {
    let mut url = Url::parse(AUTHORIZE_URL).context("invalid OpenAI authorization URL")?;
    {
        let mut query = url.query_pairs_mut();
        query.append_pair("response_type", "code");
        query.append_pair("client_id", OAUTH_CLIENT_ID);
        query.append_pair("redirect_uri", redirect_uri);
        query.append_pair("scope", OAUTH_SCOPE);
        query.append_pair("code_challenge", &pkce.challenge);
        query.append_pair("code_challenge_method", "S256");
        query.append_pair("state", state);
        query.append_pair("id_token_add_organizations", "true");
        query.append_pair("codex_cli_simplified_flow", "true");
        query.append_pair("originator", "zed");
    }
    Ok(url)
}

async fn exchange_authorization_code(
    http_client: &dyn HttpClient,
    callback: &OAuthCallback,
    redirect_uri: &str,
    pkce: &PkceChallenge,
) -> Result<StoredSession> {
    let params = [
        ("grant_type", "authorization_code"),
        ("client_id", OAUTH_CLIENT_ID),
        ("code", callback.code.as_str()),
        ("code_verifier", pkce.verifier.as_str()),
        ("redirect_uri", redirect_uri),
    ];

    let token = post_token_request(http_client, &params).await?;
    stored_session_from_token_response(token, None)
}

async fn refresh_session(
    http_client: Arc<dyn HttpClient>,
    session: StoredSession,
) -> Result<StoredSession> {
    let params = [
        ("grant_type", "refresh_token"),
        ("refresh_token", session.refresh_token.as_str()),
        ("client_id", OAUTH_CLIENT_ID),
    ];

    let token = post_token_request(http_client.as_ref(), &params).await?;
    stored_session_from_token_response(token, Some(&session))
}

async fn post_token_request(
    http_client: &dyn HttpClient,
    params: &[(&str, &str)],
) -> Result<OAuthTokenResponse> {
    let body = url::form_urlencoded::Serializer::new(String::new())
        .extend_pairs(params.iter().copied())
        .finish();

    let request = HttpRequest::builder()
        .method(Method::POST)
        .uri(TOKEN_URL)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Accept", "application/json")
        .body(AsyncBody::from(body.into_bytes()))
        .map_err(|error| anyhow!(error).context("failed to build token request"))?;

    let mut response = http_client.send(request).await?;

    if !response.status().is_success() {
        let mut error_body = String::new();
        response
            .body_mut()
            .read_to_string(&mut error_body)
            .await
            .context("failed to read OAuth token error response")?;
        bail!(
            "OpenAI OAuth token request failed with status {}: {}",
            response.status(),
            error_body
        );
    }

    let mut body = String::new();
    response
        .body_mut()
        .read_to_string(&mut body)
        .await
        .context("failed to read OAuth token response")?;

    serde_json::from_str(&body).context("failed to parse OAuth token response")
}

fn stored_session_from_token_response(
    token: OAuthTokenResponse,
    previous_session: Option<&StoredSession>,
) -> Result<StoredSession> {
    let access_token = token.access_token;
    let refresh_token = token
        .refresh_token
        .or_else(|| previous_session.map(|session| session.refresh_token.clone()))
        .ok_or_else(|| anyhow!("OpenAI OAuth token response did not include a refresh token"))?;

    let account_id = extract_account_id(&access_token)
        .ok_or_else(|| anyhow!("failed to extract ChatGPT account id from access token"))?;

    let expires_at_unix_seconds = token.expires_in.map(|seconds| {
        let expires_at = SystemTime::now() + Duration::from_secs(seconds);
        expires_at
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    });

    Ok(StoredSession {
        access_token,
        refresh_token,
        expires_at_unix_seconds,
        account_id,
    })
}

fn extract_account_id(token: &str) -> Option<String> {
    let payload = decode_jwt_payload(token)?;
    let auth = payload.get(JWT_AUTH_CLAIM)?;
    let object = auth.as_object()?;
    let account_id = object.get("chatgpt_account_id")?.as_str()?;
    if account_id.is_empty() {
        None
    } else {
        Some(account_id.to_string())
    }
}

fn decode_jwt_payload(token: &str) -> Option<serde_json::Value> {
    let mut parts = token.split('.');
    let _header = parts.next()?;
    let payload = parts.next()?;
    let _signature = parts.next()?;
    if parts.next().is_some() {
        return None;
    }

    let decoded = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload)
        .ok()?;
    serde_json::from_slice(&decoded).ok()
}

fn random_state() -> String {
    let mut bytes = [0u8; 16];
    rand::Rng::fill(&mut rand::rng(), &mut bytes);
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

async fn stream_codex_response(
    client: &dyn HttpClient,
    session: &StoredSession,
    request: ResponseRequest,
) -> Result<futures::stream::BoxStream<'static, Result<ResponsesStreamEvent>>, RequestError> {
    let uri = format!("{CODEX_API_URL}/codex/responses");
    let body =
        serde_json::to_string(&request).map_err(|error| RequestError::Other(error.into()))?;

    let request = HttpRequest::builder()
        .method(Method::POST)
        .uri(uri)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream")
        .header(
            "Authorization",
            format!("Bearer {}", session.access_token().trim()),
        )
        .header("chatgpt-account-id", session.account_id())
        .header("originator", "zed")
        .header("OpenAI-Beta", "responses=experimental")
        .body(AsyncBody::from(body))
        .map_err(|error| RequestError::Other(error.into()))?;

    let mut response = client.send(request).await?;
    if response.status().is_success() {
        let reader = futures::io::BufReader::new(response.into_body());
        Ok(reader
            .lines()
            .filter_map(|line| async move {
                match line {
                    Ok(line) => {
                        let line = line
                            .strip_prefix("data: ")
                            .or_else(|| line.strip_prefix("data:"))?;
                        if line.is_empty() || line == "[DONE]" {
                            None
                        } else {
                            match serde_json::from_str::<ResponsesStreamEvent>(line) {
                                Ok(event) => Some(Ok(event)),
                                Err(error) => {
                                    log::error!(
                                        "Failed to parse ChatGPT Codex response event: `{}`\nResponse: `{}`",
                                        error,
                                        line,
                                    );
                                    Some(Err(anyhow!(error)))
                                }
                            }
                        }
                    }
                    Err(error) => Some(Err(anyhow!(error))),
                }
            })
            .boxed())
    } else {
        let status_code = response.status();
        let headers = response.headers().clone();
        let mut body = String::new();
        response
            .body_mut()
            .read_to_string(&mut body)
            .await
            .map_err(|error| RequestError::Other(error.into()))?;

        let body = friendly_codex_error_message(status_code, &body).unwrap_or(body);

        Err(RequestError::HttpResponseError {
            provider: PROVIDER_NAME.0.to_string(),
            status_code,
            body,
            headers,
        })
    }
}

fn friendly_codex_error_message(status_code: StatusCode, body: &str) -> Option<String> {
    let envelope: CodexErrorEnvelope = serde_json::from_str(body).ok()?;
    let error = envelope.error?;

    let code = error.code.unwrap_or_default();
    let message = error.message.unwrap_or_else(|| body.to_string());

    if status_code == StatusCode::TOO_MANY_REQUESTS
        || code.contains("usage_limit")
        || code.contains("rate_limit")
    {
        let plan = error
            .plan_type
            .map(|plan| format!(" ({})", plan.to_lowercase()))
            .unwrap_or_default();

        let reset_suffix = error
            .resets_at
            .and_then(|reset_at| {
                let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs();
                let minutes = reset_at.saturating_sub(now).div_ceil(60);
                Some(format!(
                    " Try again in about {} minute{}.",
                    minutes,
                    if minutes == 1 { "" } else { "s" }
                ))
            })
            .unwrap_or_default();

        return Some(format!(
            "You have hit your ChatGPT usage limit{}.{reset_suffix}",
            plan
        ));
    }

    Some(message)
}
