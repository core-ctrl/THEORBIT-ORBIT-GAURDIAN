from pydantic import BaseModel, Field, FiniteFloat
from typing import Optional, List, Dict, Any

# ==========================================
# Core Stack & Model Selector Schemas
# ==========================================

class ModelOption(BaseModel):
    id: str = Field(..., description="Unique model identifier, e.g. guardian-native, google-gemini")
    name: str = Field(..., description="Human-readable model name")
    provider_type: str = Field(..., description="native | cloud_llm | local_llm")
    badge: Optional[str] = Field("Active", description="UI badge like 'Offline/Free', 'Thinking', 'High'")
    available: bool = Field(True, description="Whether the model is configured and ready to use")
    description: str = Field(..., description="Capabilities summary")

class AvailableModelsResponse(BaseModel):
    default_model: str
    models: List[ModelOption]

class StackFrame(BaseModel):
    filename: Optional[str] = None
    function: Optional[str] = None
    lineno: Optional[int] = None
    code: Optional[str] = None

# ==========================================
# Diagnostics & Self-Healing Schemas
# ==========================================

class AnalysisRequest(BaseModel):
    type: str = Field(..., description="Exception class, e.g. ZeroDivisionError, NullPointerException")
    title: str = Field(..., description="Error message")
    culprit: Optional[str] = Field(None, description="Culprit file and function, e.g. app/calc.py:div")
    stack_trace: Optional[List[Dict[str, Any]]] = None
    environment: Optional[str] = "production"
    platform: Optional[str] = "python"
    user_context: Optional[Dict[str, Any]] = None
    selected_model: Optional[str] = Field(None, description="Selected AI model ID from dropdown")

class AnalysisResponse(BaseModel):
    root_cause: str
    detailed_explanation: str
    suggested_fix: str
    formatted_markdown: str
    confidence: float
    provider: str
    latency_ms: float
    highlighted_code: Optional[Dict[str, Any]] = None

class HealRequest(BaseModel):
    issue_id: str
    project_id: str
    title: str
    culprit: Optional[str] = None
    code_context: Optional[str] = None
    stack_trace: Optional[str] = None
    selected_model: Optional[str] = None

class HealResponse(BaseModel):
    status: str
    patch_diff: str
    affected_file: str
    commit_message: str
    pr_title: str
    pr_body: str
    test_suggestions: List[str]
    what_to_turn_off: Optional[List[str]] = None
    what_to_fix: Optional[List[str]] = None

# ==========================================
# Statistical Anomaly Schemas
# ==========================================

class AnomalyRequest(BaseModel):
    project_id: str
    metric_name: str
    values: List[FiniteFloat]
    timestamps: Optional[List[str]] = None
    sensitivity: Optional[FiniteFloat] = Field(default=2.5, gt=0, le=10)

class AnomalyResponse(BaseModel):
    is_anomaly: bool
    confidence: float = Field(..., description="Normalized rule score for compatibility; not a probability.")
    anomaly_indices: List[int]
    baseline_mean: float
    latest_value: float
    summary: str

# ==========================================
# SRE Copilot Chat Schemas
# ==========================================

class SreChatRequest(BaseModel):
    question: str
    project_id: Optional[str] = None
    recent_errors: Optional[List[Dict[str, Any]]] = None
    recent_metrics: Optional[Dict[str, Any]] = None
    selected_model: Optional[str] = None

class SreChatResponse(BaseModel):
    answer: str
    action_items: List[str]
    root_cause_hypothesis: Optional[str] = None
    provider: str

# ==========================================
# Cybersecurity & Tampering Watchdog Schemas
# ==========================================

class SecurityInspectRequest(BaseModel):
    url: str = Field(..., description="Target request endpoint or path, e.g. /api/v1/users")
    method: str = Field("GET", description="HTTP Method")
    client_ip: Optional[str] = Field("127.0.0.1", description="Reported Client IP")
    headers: Optional[Dict[str, str]] = Field(default_factory=dict, description="Request headers (X-Forwarded-For, Host, etc.)")
    payload: Optional[Any] = Field(None, description="Request body payload")
    query_params: Optional[Dict[str, str]] = Field(default_factory=dict, description="URL query parameters")
    request_rate_per_sec: Optional[float] = Field(1.0, description="Observed rate from this IP (RPS)")
    culprit_file: Optional[str] = Field(None, description="Target source code file, e.g. app/api/auth.py")
    source_code: Optional[str] = Field(None, description="Current source code content for vulnerability analysis")
    selected_model: Optional[str] = Field(None, description="AI model to use for deep cybersec reasoning")
    send_alert: Optional[bool] = Field(True, description="Whether to dispatch instant email/in-app alert on threat")

class CodeLineHighlight(BaseModel):
    line_number: int
    content: str
    highlight_type: str = Field(..., description="'red_vulnerable' | 'green_fix' | 'neutral'")
    annotation: Optional[str] = None

class SecurityInspectResponse(BaseModel):
    is_threat: bool
    threat_level: str = Field(..., description="'NONE' | 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'")
    threat_types: List[str] = Field(default_factory=list, description="['LOCALHOST_SPOOFING', 'MASSIVE_FLOOD', 'SQL_INJECTION', etc.]")
    attack_summary: str
    attacker_ip: str
    targeted_endpoint: str
    what_to_turn_off: List[str] = Field(default_factory=list, description="Immediate mitigations / killswitches to disable or block")
    what_to_fix: List[str] = Field(default_factory=list, description="Permanent code-level fixes to implement in source code")
    code_diff: Optional[str] = None
    highlighted_code_lines: List[CodeLineHighlight] = Field(default_factory=list)
    alert_dispatched: bool = False
    alert_channel: Optional[str] = None
    alert_preview: Optional[Dict[str, Any]] = None
    provider: str
    latency_ms: float

class AlertNotification(BaseModel):
    alert_id: str
    timestamp: str
    threat_level: str
    title: str
    message: str
    attacker_ip: str
    targeted_endpoint: str
    status: str = "dispatched"
    channels: List[str] = Field(default_factory=lambda: ["in_app_banner", "email_notification"])

class GuardianHealthResponse(BaseModel):
    status: str
    version: str
    active_providers: List[str]
    capabilities: List[str]

# ==========================================
# DSN Onboarding & DevSecOps Triad Schemas
# ==========================================

class DsnProjectScanRequest(BaseModel):
    project_id: str = Field(..., description="Project ID in Orbit")
    dsn: str = Field(..., description="Orbit DSN connection string (e.g. orbit_live_...)")
    source_files: Optional[List[Dict[str, str]]] = Field(default_factory=list, description="List of source files [{'path': '...', 'content': '...'}]")
    manifest_content: Optional[str] = Field(None, description="Raw content of package.json or requirements.txt")
    manifest_type: Optional[str] = Field("package.json", description="'package.json' | 'requirements.txt'")
    endpoint_url: Optional[str] = Field(None, description="Deployed live web app target URL")

class ScaScanRequest(BaseModel):
    manifest_content: str
    manifest_type: Optional[str] = "package.json"

