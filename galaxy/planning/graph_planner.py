"""
Graph-Based Planner

Combines graph-based pathfinding (Agent+P-style) with classical planning.
Uses Multi-Device State Graph for high-level planning and classical planner
for detailed action sequences.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple

from galaxy.client.components.types import AgentProfile
from galaxy.planning.state_graph import MultiDeviceStateGraph
from galaxy.planning.planner import ClassicalPlanner, Plan
from galaxy.planning.problem import PlanningProblem
from galaxy.planning.domain_generator import DomainGenerator

logger = logging.getLogger(__name__)


class GraphPlanner:
    """
    Graph-based planner combining pathfinding with classical planning.
    
    Workflow:
    1. Build Multi-Device State Graph from current state
    2. Use pathfinding to find high-level plan structure
    3. Use classical planner for detailed action sequences
    4. Combine both for optimal plan
    """
    
    def __init__(
        self,
        classical_planner: Optional[ClassicalPlanner] = None,
        domain_generator: Optional[DomainGenerator] = None
    ):
        """
        Initialize graph planner.
        
        :param classical_planner: Classical planner instance
        :param domain_generator: Domain generator instance
        """
        self.classical_planner = classical_planner or ClassicalPlanner()
        self.domain_generator = domain_generator or DomainGenerator()
        self.logger = logging.getLogger(__name__)
    
    async def plan(
        self,
        problem: PlanningProblem,
        devices: List[AgentProfile],
        use_graph: bool = True,
        use_classical: bool = True
    ) -> Optional[Plan]:
        """
        Generate plan using graph-based and/or classical planning.
        
        :param problem: Planning problem
        :param devices: Available device profiles
        :param use_graph: Whether to use graph-based pathfinding
        :param use_classical: Whether to use classical planning
        :return: Combined plan or None if planning fails
        """
        graph_plan = None
        classical_plan = None
        
        # Step 1: Graph-based high-level planning
        if use_graph:
            graph_plan = await self._plan_with_graph(problem, devices)
        
        # Step 2: Classical planning for detailed actions
        if use_classical:
            classical_plan = await self._plan_with_classical(problem, devices)
        
        # Step 3: Combine plans
        if graph_plan and classical_plan:
            return self._combine_plans(graph_plan, classical_plan)
        elif graph_plan:
            return graph_plan
        elif classical_plan:
            return classical_plan
        else:
            return None
    
    async def _plan_with_graph(
        self,
        problem: PlanningProblem,
        devices: List[AgentProfile]
    ) -> Optional[Plan]:
        """
        Generate high-level plan using state graph pathfinding.
        
        :param problem: Planning problem
        :param devices: Available device profiles
        :return: Graph-based plan
        """
        try:
            # Build state graph
            state_graph = MultiDeviceStateGraph()
            state_graph.build_from_devices(devices)
            
            # Find path from initial state to goal
            # For now, use a simplified approach
            # In production, would identify start/goal nodes from problem
            
            # Get ready tasks
            ready_tasks = state_graph.get_ready_tasks()
            
            if not ready_tasks:
                return None
            
            # Build plan from graph path
            actions = []
            for task_node in ready_tasks:
                node = state_graph.nodes[task_node]
                if node.task_id:
                    actions.append({
                        "action": "execute-task",
                        "parameters": {
                            "task": node.task_id,
                            "device": node.device_id or devices[0].device_id if devices else None
                        },
                        "source": "graph"
                    })
            
            return Plan(
                actions=actions,
                cost=len(actions),
                metadata={"method": "graph", "graph_nodes": len(state_graph.nodes)}
            )
            
        except Exception as e:
            self.logger.error(f"Graph planning failed: {e}", exc_info=True)
            return None
    
    async def _plan_with_classical(
        self,
        problem: PlanningProblem,
        devices: List[AgentProfile]
    ) -> Optional[Plan]:
        """
        Generate detailed plan using classical planning.
        
        :param problem: Planning problem
        :param devices: Available device profiles
        :return: Classical plan
        """
        try:
            # Generate domain
            domain_str = await self.domain_generator.generate_domain(
                problem,
                devices,
                use_llm=False  # Use templates for now
            )
            
            # Generate problem string
            problem_str = problem.to_pddl()
            
            # Plan with classical planner
            plan = await self.classical_planner.plan(
                domain_str,
                problem_str,
                devices
            )
            
            if plan:
                plan.metadata["method"] = "classical"
            
            return plan
            
        except Exception as e:
            self.logger.error(f"Classical planning failed: {e}", exc_info=True)
            return None
    
    def _combine_plans(
        self,
        graph_plan: Plan,
        classical_plan: Plan
    ) -> Plan:
        """
        Combine graph-based and classical plans.
        
        :param graph_plan: Graph-based high-level plan
        :param classical_plan: Classical detailed plan
        :return: Combined plan
        """
        # Merge actions, preferring graph structure with classical details
        combined_actions = []
        
        # Use graph plan as skeleton
        graph_task_map = {
            action.get("parameters", {}).get("task"): action
            for action in graph_plan.actions
            if "task" in action.get("parameters", {})
        }
        
        # Add classical actions, merging with graph structure
        for classical_action in classical_plan.actions:
            task_id = classical_action.get("parameters", {}).get("task")
            if task_id in graph_task_map:
                # Merge: use graph structure, add classical details
                merged = graph_task_map[task_id].copy()
                merged.update({
                    "classical_details": classical_action,
                    "source": "combined"
                })
                combined_actions.append(merged)
            else:
                # Add new classical action
                combined_actions.append({
                    **classical_action,
                    "source": "classical"
                })
        
        return Plan(
            actions=combined_actions,
            cost=graph_plan.cost + classical_plan.cost,
            metadata={
                "method": "combined",
                "graph_actions": len(graph_plan.actions),
                "classical_actions": len(classical_plan.actions)
            }
        )

