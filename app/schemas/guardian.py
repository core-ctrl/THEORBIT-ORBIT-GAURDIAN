from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

class AnalyzeRequest(BaseModel):
    type: str = Field(..., description="Exception type, e.g. ZeroDivisionError, NullPointerException")
    title: str = Field(..., description="Error message or title")
    culprit: Optional[str] = Field(None, description="Culprit file and function, e.g. app/calc.py:divide")
    stack_trace: Optional[List[Dict[str, Any]]] = Field(None, description="Detailed stack trace frames")

class AnalyzeResponse(BaseModel):
    insight: str = Field(..., description="Markdown-formatted root cause, explanation, and code fix")
    provider: str = Field(..., description="Provider used: guardian-ai, claude-3-5-sonnet, or heuristic-fallback")

class HealRequest(BaseModel):
    issue_id: str
    project_id: str
    title: str
    culprit: Optional[str] = None
    stack_trace: Optional[str] = None

class HealResponse(BaseModel):
    status: str
    patch: str
    summary: str
    pr: Optional[Dict[str, Any]] = None

class AnomalyRequest(BaseModel):
    project_id: str
    metric_name: str
    values: List[float]
    timestamps: Optional[List[str]] = None

class AnomalyResponse(BaseModel):
    is_anomaly: bool
    confidence: float
    message: str

class GuardianStatusResponse(BaseModel):
    status: str
    model_connected: bool
    version: str
    open_hooks: List[str]

class SreChatRequest(BaseModel):
    question: str
    project_id: Optional[str] = None
    recent_errors: Optional[List[Dict[str, Any]]] = None
    recent_metrics: Optional[Dict[str, Any]] = None
    selected_model: Optional[str] = None

class SreChatResponse(BaseModel):
    answer: str
    action_items: List[str] = Field(default_factory=list)
    root_cause_hypothesis: Optional[str] = None
    provider: str = "guardian-ai-copilot"

class SecurityInspectRequest(BaseModel):
    url: Optional[str] = "/"
    method: Optional[str] = "GET"
    client_ip: Optional[str] = "127.0.0.1"
    headers: Optional[Dict[str, str]] = None
    payload: Optional[Any] = None
    query_params: Optional[Dict[str, str]] = None
    request_rate_per_sec: Optional[float] = 1.0
    culprit_file: Optional[str] = None
    selected_model: Optional[str] = None
    send_alert: Optional[bool] = False

class SecurityInspectResponse(BaseModel):
    is_threat: bool = False
    threat_level: str = "NONE"
    threat_types: List[str] = Field(default_factory=list)
    attack_summary: str = "No malicious patterns detected."
    attacker_ip: str = "127.0.0.1"
    targeted_endpoint: str = "/"
    what_to_turn_off: List[str] = Field(default_factory=list)
    what_to_fix: List[str] = Field(default_factory=list)
    alert_dispatched: bool = False
    provider: str = "guardian-cybersec-engine"
    latency_ms: int = 2

class ModelOption(BaseModel):
    id: str
    name: str
    provider_type: str
    badge: str
    available: bool
    description: str

class AvailableModelsResponse(BaseModel):
    default_model: str = "guardian-native-ai"
    models: List[ModelOption]

class CodeDiagnosticItem(BaseModel):
    line: int
    column: int
    severity: str
    category: str
    title: str
    explanation: str
    suggested_patch: Optional[str] = None

class CodeScanRequest(BaseModel):
    code: str
    file_path: Optional[str] = "app.js"
    language: Optional[str] = "javascript"

class CodeScanResponse(BaseModel):
    file_path: str
    diagnostics: List[CodeDiagnosticItem]
    clean: bool
    summary: str
    scan_latency_ms: float

class CodeFixRequest(BaseModel):
    code: str
    target_line: int
    replacement: str
    file_path: Optional[str] = "app.js"

class CodeFixResponse(BaseModel):
    patched_code: str
    diff: str
    status: str


