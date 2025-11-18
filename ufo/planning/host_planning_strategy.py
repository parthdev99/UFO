"""
Host Planning Strategy for UFO²

Adapts classical planning for HostAgent's multi-application workflows.
Integrates with existing plan/subtask structure.
"""

import logging
from typing import Dict, List, Optional, Any

# Reuse core planning components from Galaxy
from galaxy.planning.graph_planner import GraphPlanner
from galaxy.planning.domain_generator import DomainGenerator
from galaxy.planning.translator import PlanTranslator
from galaxy.planning.problem import PlanningProblem
from galaxy.planning.memory_retrieval import MemoryRetrieval
from ufo.planning.application_problem import ApplicationPlanningProblem
from ufo.planning.application_graph import ApplicationStateGraph

logger = logging.getLogger(__name__)


class HostPlanningStrategy:
    """
    Planning strategy for UFO² HostAgent.
    
    Adapts classical planning for:
    - Single-device, multi-application scenarios
    - HostAgent's plan/subtask structure
    - Application capabilities instead of device capabilities
    """
    
    def __init__(self, llm_client=None):
        """
        Initialize host planning strategy.
        
        :param llm_client: LLM client for domain generation
        """
        self.llm_client = llm_client
        self.domain_generator = DomainGenerator(llm_client=llm_client)
        self.graph_planner = GraphPlanner()
        self.memory_retrieval = MemoryRetrieval(llm_client=llm_client)
        self.logger = logging.getLogger(__name__)
    
    async def generate_plan(
        self,
        user_request: str,
        available_applications: List[Dict[str, Any]],
        current_plan: Optional[List[str]] = None,
        previous_subtasks: Optional[List[str]] = None,
        memory_items: Optional[List[Any]] = None,
        blackboard: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Generate plan for HostAgent using classical planning with memory retrieval.
        
        :param user_request: User's natural language request
        :param available_applications: List of available applications with capabilities
        :param current_plan: Current plan (if any)
        :param previous_subtasks: Previously completed subtasks
        :param memory_items: Memory items for context (UFO²)
        :param blackboard: Blackboard for shared context (UFO²)
        :return: Dictionary with 'plan' (List[str]) and 'subtask' (str)
        """
        try:
            # Step 0: Retrieve relevant past observations (PAL-UI style)
            current_state = {
                "applications": [app.get("name") for app in available_applications],
                "capabilities": list(set(
                    cap for app in available_applications for cap in app.get("capabilities", [])
                ))
            }
            
            retrieved_observations = await self.memory_retrieval.retrieve_relevant_observations(
                current_task=user_request,
                current_state=current_state,
                max_observations=5
            )
            
            # Step 1: Create application-specific planning problem
            problem = ApplicationPlanningProblem.from_request(
                user_request,
                available_applications,
                previous_subtasks
            )
            
            # Add retrieved observations to problem metadata
            if retrieved_observations:
                problem.metadata["retrieved_observations"] = retrieved_observations
                self.logger.info(f"Retrieved {len(retrieved_observations)} relevant observations for planning")
            
            # Step 2: Generate plan using graph + classical planning
            # Convert applications to AgentProfile-like structure for compatibility
            app_profiles = self._applications_to_profiles(available_applications)
            
            plan = await self.graph_planner.plan(
                problem=problem,
                devices=app_profiles,  # Reuse device interface for applications
                use_graph=True,
                use_classical=True
            )
            
            if not plan:
                return self._fallback_plan(user_request)
            
            # Step 3: Convert plan to HostAgent format
            return self._plan_to_hostagent_format(plan, user_request)
            
        except Exception as e:
            self.logger.error(f"Planning failed: {e}", exc_info=True)
            return self._fallback_plan(user_request)
    
    def _applications_to_profiles(self, applications: List[Dict[str, Any]]) -> List:
        """
        Convert application info to AgentProfile-like structure.
        
        This allows reuse of Galaxy planning components.
        """
        from galaxy.client.components.types import AgentProfile, DeviceStatus
        
        profiles = []
        for app in applications:
            # Map application to "device" profile
            profile = AgentProfile(
                device_id=app.get("name", "unknown"),
                server_url="local",  # Single device
                os="Windows",
                capabilities=app.get("capabilities", []),
                metadata={
                    "application": True,
                    "process_name": app.get("process_name"),
                    "root_name": app.get("root_name"),
                    **app.get("metadata", {})
                },
                status=DeviceStatus.IDLE  # Application available
            )
            profiles.append(profile)
        
        return profiles
    
    def _plan_to_hostagent_format(
        self,
        plan: Any,
        user_request: str
    ) -> Dict[str, Any]:
        """
        Convert classical plan to HostAgent's plan/subtask format.
        
        :param plan: Classical plan object
        :param user_request: Original user request
        :return: Dictionary with 'plan' and 'subtask' keys
        """
        # Extract plan steps from actions
        plan_steps = []
        current_subtask = None
        
        for i, action in enumerate(plan.actions):
            action_name = action.get("action", "")
            parameters = action.get("parameters", {})
            
            # Convert action to natural language step
            step = self._action_to_step(action_name, parameters)
            plan_steps.append(step)
            
            # First action becomes current subtask
            if i == 0:
                current_subtask = step
        
        return {
            "plan": plan_steps,
            "subtask": current_subtask or user_request,
            "planning_method": plan.metadata.get("method", "classical")
        }
    
    def _action_to_step(self, action_name: str, parameters: Dict[str, Any]) -> str:
        """Convert action to natural language plan step"""
        app_name = parameters.get("device", parameters.get("application", "application"))
        
        action_map = {
            "assign-task": f"Open {app_name}",
            "execute-task": f"Execute task in {app_name}",
            "complete-task": f"Complete task in {app_name}",
            "transfer-data": f"Transfer data from {parameters.get('from')} to {parameters.get('to')}"
        }
        
        return action_map.get(action_name, f"{action_name} on {app_name}")
    
    def _fallback_plan(self, user_request: str) -> Dict[str, Any]:
        """Fallback to simple plan if planning fails"""
        return {
            "plan": [user_request],
            "subtask": user_request,
            "planning_method": "fallback"
        }

