"""Bot module for the hotel booking bot."""

# Import from restructured modules
from .processors.pipeline import create_services, create_pipeline
from .infrastructure.transport import create_transport
from .infrastructure.events import setup_event_handlers, setup_llm_handlers
from .core.coordinator import SimpleMultiAgentCoordinator
