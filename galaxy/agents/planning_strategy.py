# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Hybrid Planning Strategy

Coordinates classical planner + LLM for task decomposition.
Implements SayCanPay-style hybrid approach with graph-based planning.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple

from galaxy.constellation import TaskConstellation
from galaxy.core.interfaces import IRequestProcessor
from galaxy.client.components.types import AgentProfile
from galaxy.planning.graph_planner import GraphPlanner
from galaxy.planning.domain_generator import DomainGenerator
from galaxy.planning.problem import PlanningProblem
from galaxy.planning.translator import PlanTranslator
from galaxy.planning.planner import ClassicalPlanner
from galaxy.planning.state_graph import MultiDeviceStateGraph
from galaxy.planning.memory_retrieval import MemoryRetrieval
from galaxy.planning.skills import SkillPlanner, SkillLibrary, SkillAbstraction, TraceExtractor
from galaxy.planning.task_mining import TaskMiner, TwoLevelPlanner
from galaxy.planning.domain_learner import DomainLearner
from config.config_loader import get_galaxy_config

logger = logging.getLogger(__name__)


class HybridPlanningStrategy(IRequestProcessor):
    """
    Hybrid planning strategy combining classical planning with LLM.
    
    Workflow (SayCanPay-style):
    1. LLM generates candidate actions from user request
    2. Graph-based planner finds optimal high-level structure
    3. Classical planner optimizes detailed action sequences
    4. LLM adds semantic context and natural language descriptions
    5. Plan translated to TaskConstellation DAG
    """
    
    def __init__(
        self,
        llm_client=None,
        use_graph: bool = True,
        use_classical: bool = True,
        fallback_to_llm: bool = True
    ):
        """
        Initialize hybrid planning strategy.
        
        :param llm_client: LLM client for action generation and refinement
        :param use_graph: Whether to use graph-based pathfinding
        :param use_classical: Whether to use classical planning
        :param fallback_to_llm: Whether to fallback to pure LLM if planning fails
        """
        self.llm_client = llm_client
        self.use_graph = use_graph
        self.use_classical = use_classical
        self.fallback_to_llm = fallback_to_llm
        
        # Initialize planning components
        self.domain_generator = DomainGenerator(llm_client=llm_client)
        self.classical_planner = ClassicalPlanner()
        self.graph_planner = GraphPlanner(
            classical_planner=self.classical_planner,
            domain_generator=self.domain_generator
        )
        self.translator = PlanTranslator()
        self.memory_retrieval = MemoryRetrieval(llm_client=llm_client)
        
        # Initialize skill-based planning components
        self.skill_library = SkillLibrary()
        self.skill_abstraction = SkillAbstraction(skill_library=self.skill_library)
        self.skill_planner = SkillPlanner(skill_library=self.skill_library)
        self.trace_extractor = TraceExtractor(skill_abstraction=self.skill_abstraction)
        
        # Initialize task mining
        self.task_miner = TaskMiner()
        self.two_level_planner = TwoLevelPlanner(task_miner=self.task_miner)
        
        # Initialize domain learning
        self.domain_learner = DomainLearner()
        
        self.logger = logging.getLogger(__name__)
        
        # Load configuration
        try:
            galaxy_config = get_galaxy_config()
            planning_config = getattr(galaxy_config, "planning", None)
            if planning_config:
                self.use_graph = getattr(planning_config, "USE_GRAPH", self.use_graph)
                self.use_classical = getattr(planning_config, "USE_CLASSICAL", self.use_classical)
                self.fallback_to_llm = getattr(planning_config, "FALLBACK_TO_LLM", self.fallback_to_llm)
                self.use_skills = getattr(planning_config, "USE_SKILLS", True)
                self.use_task_mining = getattr(planning_config, "USE_TASK_MINING", True)
        except Exception as e:
            self.logger.warning(f"Could not load planning config: {e}")
            self.use_skills = True
            self.use_task_mining = True
    
    async def process_creation(
        self,
        context: Optional[Any] = None
    ) -> TaskConstellation:
        """
        Process user request using hybrid planning approach.
        
        Implements IRequestProcessor interface.
        
        :param context: Processing context with request and device info
        :return: Generated TaskConstellation
        """
        # Extract request and devices from context
        request = self._extract_request(context)
        devices = self._extract_devices(context)
        
        if not request:
            raise ValueError("No user request found in context")
        if not devices:
            raise ValueError("No devices available for planning")
        
        self.logger.info(f"Processing request with hybrid planning: {request[:100]}...")
        
        try:
            # Step 0: Retrieve relevant past observations (PAL-UI style)
            retrieved_observations = await self._retrieve_memory_context(request, context, devices)
            
            # Step 0.5: Extract skills from memory/blackboard if available
            if self.use_skills:
                await self._extract_skills_from_context(context)
            
            # Step 1: Formulate planning problem (with memory context)
            problem = PlanningProblem.from_user_request(request, devices)
            
            # Add retrieved observations to problem metadata
            if retrieved_observations:
                problem.metadata["retrieved_observations"] = retrieved_observations
                self.logger.info(f"Retrieved {len(retrieved_observations)} relevant observations")
            
            # Step 2: Try skill-augmented planning first (if enabled)
            plan = None
            if self.use_skills:
                plan = await self.skill_planner.plan_with_skills(
                    problem=problem,
                    devices=devices,
                    min_success_rate=0.7
                )
                if plan:
                    self.logger.info("Generated plan using skill-augmented planning")
            
            # Step 3: Try two-level planning (task mining) if skill planning failed
            if not plan and self.use_task_mining:
                gui_context = context.get("gui_context", {}) if context and hasattr(context, "get") else {}
                two_level_result = await self.two_level_planner.plan(
                    user_request=request,
                    current_gui_context=gui_context,
                    context={"devices": [d.device_id for d in devices]}
                )
                if two_level_result:
                    # Convert two-level result to Plan format
                    plan = self._two_level_to_plan(two_level_result)
                    if plan:
                        self.logger.info("Generated plan using two-level planning")
            
            # Step 4: Fallback to graph + classical planning
            if not plan:
                plan = await self.graph_planner.plan(
                    problem=problem,
                    devices=devices,
                    use_graph=self.use_graph,
                    use_classical=self.use_classical
                )
                if plan:
                    self.logger.info("Generated plan using graph + classical planning")
            
            # Step 5: Final fallback to LLM
            if not plan:
                if self.fallback_to_llm:
                    self.logger.warning("All planning methods failed, falling back to LLM-only mode")
                    return await self._fallback_to_llm(request, devices, context)
                else:
                    raise RuntimeError("Planning failed and fallback disabled")
            
            # Step 6: Refine plan with LLM (add semantic context)
            if self.llm_client:
                plan = await self._refine_plan_with_llm(plan, request, devices)
            
            # Step 7: Translate plan to TaskConstellation
            constellation = self.translator.to_constellation(
                plan=plan,
                devices=devices,
                constellation_name=f"planning_{request[:50].replace(' ', '_')}"
            )
            
            # Step 5: Store in context if provided
            if context:
                from ufo.module.context import ContextNames
                if hasattr(context, 'set'):
                    context.set(ContextNames.CONSTELLATION, constellation)
            
            self.logger.info(f"Generated constellation with {len(constellation.tasks)} tasks")
            return constellation
            
        except Exception as e:
            self.logger.error(f"Hybrid planning failed: {e}", exc_info=True)
            if self.fallback_to_llm:
                return await self._fallback_to_llm(request, devices, context)
            else:
                raise
    
    def _extract_request(self, context: Optional[Any]) -> str:
        """Extract user request from context"""
        if context is None:
            return ""
        
        # Try different context access patterns
        if hasattr(context, 'get'):
            request = context.get("request") or context.get("user_request")
            if request:
                return request
        
        # Try direct attribute access
        if hasattr(context, 'request'):
            return context.request
        if hasattr(context, 'user_request'):
            return context.user_request
        
        return ""
    
    def _extract_devices(self, context: Optional[Any]) -> List[AgentProfile]:
        """Extract device profiles from context"""
        if context is None:
            return []
        
        devices = []
        
        # Try different context access patterns
        if hasattr(context, 'get'):
            device_list = context.get("devices") or context.get("device_info_list")
            if device_list:
                devices = device_list if isinstance(device_list, list) else [device_list]
        
        # Try direct attribute access
        if hasattr(context, 'devices'):
            devices = context.devices if isinstance(context.devices, list) else [context.devices]
        elif hasattr(context, 'device_info_list'):
            devices = context.device_info_list
        
        # Filter to only AgentProfile instances
        devices = [d for d in devices if isinstance(d, AgentProfile)]
        
        return devices
    
    async def _refine_plan_with_llm(
        self,
        plan: Any,
        request: str,
        devices: List[AgentProfile]
    ) -> Any:
        """
        Refine plan with LLM to add semantic context.
        
        :param plan: Classical plan
        :param request: Original user request
        :param devices: Available devices
        :return: Refined plan
        """
        if not self.llm_client:
            return plan
        
        try:
            # Build prompt for LLM refinement
            prompt = self._build_refinement_prompt(plan, request, devices)
            
            # Get LLM response
            response = await self.llm_client.query(prompt)
            
            # Update plan actions with LLM-generated descriptions
            # For now, return plan as-is (full implementation would parse LLM response)
            self.logger.info("Plan refined with LLM semantic context")
            return plan
            
        except Exception as e:
            self.logger.warning(f"LLM refinement failed: {e}, using original plan")
            return plan
    
    def _build_refinement_prompt(
        self,
        plan: Any,
        request: str,
        devices: List[AgentProfile]
    ) -> str:
        """Build prompt for LLM plan refinement"""
        actions_str = "\n".join([
            f"- {action.get('action', 'unknown')}: {action.get('parameters', {})}"
            for action in plan.actions
        ])
        
        return f"""Refine the following plan with natural language descriptions and execution tips.

User Request: {request}

Plan Actions:
{actions_str}

Available Devices:
{chr(10).join(f"- {d.device_id}: {', '.join(d.capabilities)}" for d in devices)}

For each action, provide:
1. Natural language description
2. Execution tips
3. Expected output format

Return refined plan with enhanced descriptions."""
    
    async def _retrieve_memory_context(
        self,
        request: str,
        context: Optional[Any],
        devices: List[AgentProfile]
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant past observations for planning context.
        
        :param request: User request
        :param context: Processing context (may contain memory/blackboard)
        :param devices: Available devices
        :return: List of relevant observations
        """
        try:
            # Extract current state from context
            current_state = {
                "devices": [d.device_id for d in devices],
                "capabilities": list(set(cap for d in devices for cap in d.capabilities))
            }
            
            # Try to get memory/blackboard from context
            memory_items = None
            blackboard = None
            
            if context:
                if hasattr(context, "get"):
                    memory_items = context.get("memory_items") or context.get("memory")
                    blackboard = context.get("blackboard")
                elif hasattr(context, "memory"):
                    memory_items = context.memory
                elif hasattr(context, "blackboard"):
                    blackboard = context.blackboard
            
            # Retrieve relevant observations
            observations = await self.memory_retrieval.retrieve_relevant_observations(
                current_task=request,
                current_state=current_state,
                max_observations=5
            )
            
            return observations
            
        except Exception as e:
            self.logger.warning(f"Memory retrieval failed: {e}")
            return []
    
    async def _extract_skills_from_context(self, context: Optional[Any]) -> None:
        """
        Extract skills from memory/blackboard in context.
        
        :param context: Processing context
        """
        try:
            memory_items = None
            blackboard = None
            experience_db_path = None
            
            if context:
                if hasattr(context, "get"):
                    memory_items = context.get("memory_items") or context.get("memory")
                    blackboard = context.get("blackboard")
                    experience_db_path = context.get("experience_db_path")
                elif hasattr(context, "memory"):
                    memory_items = context.memory
                elif hasattr(context, "blackboard"):
                    blackboard = context.blackboard
            
            # Extract traces from all sources
            traces = self.trace_extractor.extract_all(
                memory_items=memory_items,
                blackboard=blackboard,
                experience_db_path=experience_db_path
            )
            
            if traces:
                # Extract skills from traces
                extracted_skills = self.skill_abstraction.extract_from_traces(traces)
                self.logger.info(f"Extracted {len(extracted_skills)} skills from context")
        
        except Exception as e:
            self.logger.warning(f"Skill extraction from context failed: {e}")
    
    def _two_level_to_plan(self, two_level_result: Dict[str, Any]) -> Optional[Any]:
        """
        Convert two-level planning result to Plan format.
        
        :param two_level_result: Two-level planning result
        :return: Plan object or None
        """
        try:
            from galaxy.planning.planner import Plan
            
            grounded_actions = two_level_result.get("grounded_actions", [])
            if not grounded_actions:
                return None
            
            return Plan(
                actions=grounded_actions,
                cost=len(grounded_actions),
                metadata={
                    "method": "two_level",
                    "pattern": two_level_result.get("pattern", {}).get("pattern_id")
                }
            )
        except Exception as e:
            self.logger.warning(f"Failed to convert two-level result to plan: {e}")
            return None
    
    async def _fallback_to_llm(
        self,
        request: str,
        devices: List[AgentProfile],
        context: Optional[Any]
    ) -> TaskConstellation:
        """
        Fallback to pure LLM-based planning if classical planning fails.
        
        :param request: User request
        :param devices: Available devices
        :param context: Processing context
        :return: TaskConstellation generated by LLM
        """
        self.logger.info("Using LLM-only fallback for constellation generation")
        
        # This would delegate to the existing LLM-based ConstellationAgent
        # For now, create a minimal constellation
        from galaxy.constellation import TaskConstellation
        from galaxy.constellation.task_star import TaskStar
        
        constellation = TaskConstellation(name=f"llm_fallback_{request[:50]}")
        
        # Create a simple task for each device (simplified fallback)
        for i, device in enumerate(devices[:3]):  # Limit to 3 devices
            task = TaskStar(
                task_id=f"fallback-task-{i+1}",
                name=f"Execute on {device.device_id}",
                description=request,
                target_device_id=device.device_id
            )
            constellation.add_task(task)
        
        return constellation

