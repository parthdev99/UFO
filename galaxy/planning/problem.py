"""
Planning Problem Formulation

Formulates planning problems from user requests and device capabilities.
"""

import logging
from typing import Dict, List, Optional, Any, Set
from dataclasses import dataclass, field

from galaxy.client.components.types import AgentProfile

logger = logging.getLogger(__name__)


@dataclass
class PlanningProblem:
    """
    Represents a planning problem with initial state, goal, and constraints.
    """
    problem_name: str
    initial_state: Dict[str, Any]
    goal: Dict[str, Any]
    objects: Dict[str, List[str]] = field(default_factory=dict)
    constraints: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate problem structure"""
        if not self.initial_state:
            raise ValueError("Initial state cannot be empty")
        if not self.goal:
            raise ValueError("Goal cannot be empty")
    
    @classmethod
    def from_user_request(
        cls,
        user_request: str,
        devices: List[AgentProfile],
        initial_state: Optional[Dict[str, Any]] = None
    ) -> "PlanningProblem":
        """
        Create a planning problem from user request and available devices.
        
        :param user_request: Natural language user request
        :param devices: List of available device profiles
        :param initial_state: Optional initial state (auto-generated if None)
        :return: PlanningProblem instance
        """
        # Generate initial state from device statuses
        if initial_state is None:
            initial_state = {
                "devices_available": [d.device_id for d in devices if d.status.value in ["idle", "connected"]],
                "devices_busy": [d.device_id for d in devices if d.status.value == "busy"],
                "capabilities": {}
            }
            
            # Map capabilities by device
            for device in devices:
                initial_state["capabilities"][device.device_id] = device.capabilities
        
        # Extract goal from user request (simplified - LLM will refine)
        goal = {
            "description": user_request,
            "required_capabilities": cls._extract_required_capabilities(user_request),
            "devices_needed": cls._estimate_devices_needed(user_request, devices)
        }
        
        # Create objects dictionary
        objects = {
            "device": [d.device_id for d in devices],
            "capability": list(set(
                cap for d in devices for cap in d.capabilities
            ))
        }
        
        return cls(
            problem_name=f"problem_{user_request[:50].replace(' ', '_')}",
            initial_state=initial_state,
            goal=goal,
            objects=objects,
            metadata={"user_request": user_request}
        )
    
    @staticmethod
    def _extract_required_capabilities(request: str) -> List[str]:
        """
        Extract required capabilities from user request (simplified).
        In practice, LLM would do this more accurately.
        """
        capabilities = []
        request_lower = request.lower()
        
        capability_keywords = {
            "excel": ["excel", "spreadsheet"],
            "word": ["word", "document"],
            "email": ["email", "outlook", "mail"],
            "web": ["browser", "web", "url"],
            "database": ["database", "sql", "db"],
            "file": ["file", "folder", "directory"],
            "log": ["log", "logs"],
            "process": ["process", "analyze", "compute"]
        }
        
        for cap, keywords in capability_keywords.items():
            if any(kw in request_lower for kw in keywords):
                capabilities.append(cap)
        
        return capabilities
    
    @staticmethod
    def _estimate_devices_needed(
        request: str,
        devices: List[AgentProfile]
    ) -> List[str]:
        """
        Estimate which devices might be needed based on request.
        """
        required_caps = PlanningProblem._extract_required_capabilities(request)
        needed_devices = []
        
        for device in devices:
            if any(cap in device.capabilities for cap in required_caps):
                needed_devices.append(device.device_id)
        
        return needed_devices
    
    def to_pddl(self) -> str:
        """
        Convert problem to PDDL format (simplified representation).
        Full PDDL generation would be done by DomainGenerator.
        """
        objects_str = "\n    ".join([
            f"{obj} - {obj_type}"
            for obj_type, objs in self.objects.items()
            for obj in objs
        ])
        
        init_str = "\n    ".join([
            f"({key} {' '.join(str(v) for v in (val if isinstance(val, list) else [val]))})"
            for key, val in self.initial_state.items()
            if val
        ])
        
        goal_str = "\n    ".join([
            f"({key} {' '.join(str(v) for v in (val if isinstance(val, list) else [val]))})"
            for key, val in self.goal.items()
            if val and key != "description"
        ])
        
        return f"""(define (problem {self.problem_name})
    (:domain multi-device-orchestration)
    (:objects
        {objects_str}
    )
    (:init
        {init_str}
    )
    (:goal
        (and
            {goal_str}
        )
    )
)"""

