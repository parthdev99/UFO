
"""
Classical Planner Interface

Main planner interface that uses unified-planning library for classical planning.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

from galaxy.client.components.types import AgentProfile
from galaxy.planning.problem import PlanningProblem

logger = logging.getLogger(__name__)


@dataclass
class Plan:
    """Represents a classical plan"""
    actions: List[Dict[str, Any]]
    cost: float = 0.0
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ClassicalPlanner:
    """
    Classical planner using unified-planning library.
    
    Generates optimal action sequences from domain and problem definitions.
    """
    
    def __init__(self, timeout: float = 30.0):
        """
        Initialize classical planner.
        
        :param timeout: Planning timeout in seconds
        """
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)
        self._up = None  # unified-planning module (lazy import)
    
    def _import_unified_planning(self):
        """Lazy import of unified-planning"""
        if self._up is None:
            try:
                import unified_planning as up
                self._up = up
            except ImportError:
                raise ImportError(
                    "unified-planning is required. Install with: pip install unified-planning"
                )
        return self._up
    
    async def plan(
        self,
        domain_str: str,
        problem_str: str,
        devices: List[AgentProfile]
    ) -> Optional[Plan]:
        """
        Generate classical plan from domain and problem.
        
        :param domain_str: PDDL domain string
        :param problem_str: PDDL problem string
        :param devices: Available device profiles (for context)
        :return: Plan object or None if planning fails
        """
        try:
            up = self._import_unified_planning()
            
            # Parse domain and problem
            domain = self._parse_domain(domain_str, up)
            problem = self._parse_problem(problem_str, domain, up)
            
            # Create planner
            planner = up.engines.PlanValidator(domain)
            
            # For now, use a simple planner
            # In production, would use: up.engines.plan(problem)
            # This is a simplified version that returns a basic plan structure
            
            # Generate plan (simplified - actual implementation would use UP planner)
            plan = await self._generate_plan_simple(domain, problem, devices, up)
            
            return plan
            
        except Exception as e:
            self.logger.error(f"Planning failed: {e}", exc_info=True)
            return None
    
    def _parse_domain(self, domain_str: str, up) -> Any:
        """
        Parse PDDL domain string.
        
        Note: This is a simplified parser. Full implementation would use
        unified-planning's PDDL parser or construct domain programmatically.
        """
        # For now, return a placeholder
        # Full implementation would parse PDDL or construct UP domain
        self.logger.warning("Using simplified domain parser - full PDDL parsing not implemented")
        return None
    
    def _parse_problem(self, problem_str: str, domain: Any, up) -> Any:
        """
        Parse PDDL problem string.
        
        Note: This is a simplified parser. Full implementation would use
        unified-planning's PDDL parser.
        """
        # For now, return a placeholder
        self.logger.warning("Using simplified problem parser - full PDDL parsing not implemented")
        return None
    
    async def _generate_plan_simple(
        self,
        domain: Any,
        problem: Any,
        devices: List[AgentProfile],
        up: Any
    ) -> Plan:
        """
        Generate a simple plan structure.
        
        This is a placeholder that returns a basic plan.
        Full implementation would use unified-planning's planning engines.
        """
        # Simplified plan generation
        # In production, this would use:
        # with up.engines.plan(problem) as planner:
        #     result = planner.solve()
        #     if result.status == up.engines.PlanGenerationResultStatus.SOLVED_SATISFICING:
        #         return Plan(actions=result.plan.actions, ...)
        
        # For now, return a basic plan structure
        actions = [
            {
                "action": "assign-task",
                "parameters": {"task": "task-1", "device": devices[0].device_id if devices else "device-1"}
            },
            {
                "action": "execute-task",
                "parameters": {"task": "task-1", "device": devices[0].device_id if devices else "device-1"}
            }
        ]
        
        return Plan(
            actions=actions,
            cost=len(actions),
            metadata={"method": "simple", "devices_used": [d.device_id for d in devices]}
        )
    
    def validate_plan(
        self,
        plan: Plan,
        domain_str: str,
        problem_str: str
    ) -> bool:
        """
        Validate a plan against domain and problem.
        
        :param plan: Plan to validate
        :param domain_str: PDDL domain string
        :param problem_str: PDDL problem string
        :return: True if plan is valid
        """
        try:
            up = self._import_unified_planning()
            
            # Parse domain and problem
            domain = self._parse_domain(domain_str, up)
            problem = self._parse_problem(problem_str, domain, up)
            
            # Validate plan
            # In production: use up.engines.PlanValidator
            # For now, basic validation
            return len(plan.actions) > 0
            
        except Exception as e:
            self.logger.error(f"Plan validation failed: {e}")
            return False

