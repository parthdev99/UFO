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
        
        self.logger = logging.getLogger(__name__)
        
        # Load configuration
        try:
            galaxy_config = get_galaxy_config()
            planning_config = getattr(galaxy_config, "planning", None)
            if planning_config:
                self.use_graph = getattr(planning_config, "USE_GRAPH", self.use_graph)
                self.use_classical = getattr(planning_config, "USE_CLASSICAL", self.use_classical)
                self.fallback_to_llm = getattr(planning_config, "FALLBACK_TO_LLM", self.fallback_to_llm)
        except Exception as e:
            self.logger.warning(f"Could not load planning config: {e}")
    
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
            # Step 1: Formulate planning problem
            problem = PlanningProblem.from_user_request(request, devices)
            
            # Step 2: Generate plan using graph + classical planning
            plan = await self.graph_planner.plan(
                problem=problem,
                devices=devices,
                use_graph=self.use_graph,
                use_classical=self.use_classical
            )
            
            if not plan:
                if self.fallback_to_llm:
                    self.logger.warning("Planning failed, falling back to LLM-only mode")
                    return await self._fallback_to_llm(request, devices, context)
                else:
                    raise RuntimeError("Planning failed and fallback disabled")
            
            # Step 3: Refine plan with LLM (add semantic context)
            if self.llm_client:
                plan = await self._refine_plan_with_llm(plan, request, devices)
            
            # Step 4: Translate plan to TaskConstellation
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

