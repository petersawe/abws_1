"""ABWS — AI Bootstrap Wealth System."""
from .core.secrets import secrets, redact, generate_env_template
from .core.inference import InferenceClient, InferenceResponse, API_MODELS, OLLAMA_MODELS
from .core.tracer import tracer, Tracer, Span
from .core.guard import sanitizer, InputSanitizer, InjectionError, run_tc005
from .core.hitl import hitl, HITLGateManager, GateID, require_approval
from .memory.store import AgentMemory, WorkingMemory, EpisodicMemory, SemanticMemory
from .agents.base import BaseAgent
from .agents.orchestrator import MasterOrchestrator, ExecutionPlan
from .agents.market import MarketIntelligenceAgent
from .agents.specialists import (
    ProductBuilderAgent,
    ContentEngineAgent,
    ConsultingDeliveryAgent,
    RevenueOpsAgent,
    OSSGrowthAgent,
    ResearchAgent,
    DevExAgent,
    PipelineMonitorAgent,
)
from .factory import build_system, ABWSSystem

__version__ = "1.0.0"
__all__ = [
    "secrets", "redact", "generate_env_template",
    "InferenceClient", "InferenceResponse", "API_MODELS", "OLLAMA_MODELS",
    "tracer", "Tracer", "Span",
    "sanitizer", "InputSanitizer", "InjectionError", "run_tc005",
    "hitl", "HITLGateManager", "GateID", "require_approval",
    "AgentMemory", "WorkingMemory", "EpisodicMemory", "SemanticMemory",
    "BaseAgent",
    "MasterOrchestrator", "ExecutionPlan",
    "MarketIntelligenceAgent", "ProductBuilderAgent", "ContentEngineAgent",
    "ConsultingDeliveryAgent", "RevenueOpsAgent", "OSSGrowthAgent",
    "ResearchAgent", "DevExAgent", "PipelineMonitorAgent",
    "build_system", "ABWSSystem",
]
