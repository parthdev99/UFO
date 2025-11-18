"""
Graph-Based Planner

Combines graph-based pathfinding (Agent+P-style) with classical planning.
Uses Multi-Device State Graph for high-level planning and classical planner
for detailed action sequences.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple, Callable
import math

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    nx = None
    HAS_NETWORKX = False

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
            graph_plan = await self._plan_with_graph(problem, devices, algorithm="astar")
        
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
        devices: List[AgentProfile],
        algorithm: str = "astar"
    ) -> Optional[Plan]:
        """
        Generate high-level plan using state graph pathfinding with advanced algorithms.
        
        :param problem: Planning problem
        :param devices: Available device profiles
        :param algorithm: Pathfinding algorithm ("astar", "dijkstra", "bfs")
        :return: Graph-based plan
        """
        try:
            # Build state graph
            state_graph = MultiDeviceStateGraph()
            state_graph.build_from_devices(devices)
            
            # Identify start and goal nodes from problem
            start_nodes = self._identify_start_nodes(state_graph, problem, devices)
            goal_nodes = self._identify_goal_nodes(state_graph, problem, devices)
            
            if not start_nodes or not goal_nodes:
                # Fallback to ready tasks approach
                ready_tasks = state_graph.get_ready_tasks()
                if not ready_tasks:
                    return None
                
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
            
            # Find optimal path using selected algorithm
            best_path = None
            best_cost = float('inf')
            
            for start_node in start_nodes:
                for goal_node in goal_nodes:
                    if algorithm == "astar":
                        path = self._find_path_astar(
                            state_graph,
                            start_node,
                            goal_node,
                            problem
                        )
                    elif algorithm == "dijkstra":
                        path = self._find_path_dijkstra(
                            state_graph,
                            start_node,
                            goal_node
                        )
                    else:
                        path = state_graph.find_path(start_node, goal_node, algorithm="bfs")
                    
                    if path:
                        # Calculate path cost
                        path_cost = self._calculate_path_cost(state_graph, path)
                        if path_cost < best_cost:
                            best_cost = path_cost
                            best_path = path
            
            if not best_path:
                return None
            
            # Convert path to plan actions
            actions = self._path_to_actions(state_graph, best_path, devices)
            
            return Plan(
                actions=actions,
                cost=best_cost,
                metadata={
                    "method": f"graph_{algorithm}",
                    "graph_nodes": len(state_graph.nodes),
                    "path_length": len(best_path),
                    "algorithm": algorithm
                }
            )
            
        except Exception as e:
            self.logger.error(f"Graph planning failed: {e}", exc_info=True)
            return None
    
    def _find_path_astar(
        self,
        state_graph: MultiDeviceStateGraph,
        start_node: str,
        goal_node: str,
        problem: PlanningProblem
    ) -> Optional[List[str]]:
        """
        Find path using A* algorithm with goal similarity heuristic.
        
        :param state_graph: State graph
        :param start_node: Start node ID
        :param goal_node: Goal node ID
        :param problem: Planning problem for heuristic calculation
        :return: Path as list of node IDs
        """
        if not HAS_NETWORKX:
            return state_graph.find_path(start_node, goal_node, algorithm="bfs")
        
        def heuristic(u: str, v: str) -> float:
            """Goal similarity heuristic for A*"""
            if u not in state_graph.nodes or v not in state_graph.nodes:
                return 1.0
            
            u_node = state_graph.nodes[u]
            v_node = state_graph.nodes[v]
            
            # Base distance
            base_distance = 1.0
            
            # Goal similarity: check if node states match goal requirements
            goal_similarity = self._calculate_goal_similarity(u_node, v_node, problem)
            
            # Combine base distance with goal similarity
            # Lower similarity = higher heuristic (further from goal)
            return base_distance * (1.0 - goal_similarity)
        
        try:
            path = nx.astar_path(
                state_graph.graph,
                start_node,
                goal_node,
                heuristic=heuristic,
                weight="weight"  # Use weight (probability-adjusted cost)
            )
            return path
        except nx.NetworkXNoPath:
            return None
    
    def _find_path_dijkstra(
        self,
        state_graph: MultiDeviceStateGraph,
        start_node: str,
        goal_node: str
    ) -> Optional[List[str]]:
        """
        Find path using Dijkstra's algorithm (shortest path with known costs).
        
        :param state_graph: State graph
        :param start_node: Start node ID
        :param goal_node: Goal node ID
        :return: Path as list of node IDs
        """
        if not HAS_NETWORKX:
            return state_graph.find_path(start_node, goal_node, algorithm="bfs")
        
        try:
            path = nx.shortest_path(
                state_graph.graph,
                start_node,
                goal_node,
                weight="weight"  # Use weight for probability-adjusted costs
            )
            return path
        except nx.NetworkXNoPath:
            return None
    
    def _calculate_goal_similarity(
        self,
        node: Any,
        goal_node: Any,
        problem: PlanningProblem
    ) -> float:
        """
        Calculate similarity between node state and goal requirements.
        
        :param node: Current node
        :param goal_node: Goal node
        :param problem: Planning problem
        :return: Similarity score between 0.0 and 1.0
        """
        similarity = 0.0
        
        # Check device/capability matches
        goal_capabilities = problem.goal.get("required_capabilities", [])
        goal_devices = problem.goal.get("devices_needed", [])
        
        node_capabilities = node.metadata.get("capabilities", [])
        node_device = node.device_id
        
        # Capability similarity
        if goal_capabilities and node_capabilities:
            matching_caps = set(goal_capabilities) & set(node_capabilities)
            similarity += 0.5 * (len(matching_caps) / max(len(goal_capabilities), 1))
        
        # Device similarity
        if goal_devices and node_device:
            if node_device in goal_devices:
                similarity += 0.5
        
        # State similarity (if states match)
        if node.state and goal_node.state:
            if node.state == goal_node.state:
                similarity += 0.3
        
        return min(similarity, 1.0)
    
    def _calculate_path_cost(
        self,
        state_graph: MultiDeviceStateGraph,
        path: List[str]
    ) -> float:
        """
        Calculate total cost of a path.
        
        :param state_graph: State graph
        :param path: List of node IDs
        :return: Total path cost
        """
        total_cost = 0.0
        
        for i in range(len(path) - 1):
            from_node = path[i]
            to_node = path[i + 1]
            
            edge_key = (from_node, to_node)
            if edge_key in state_graph.edges:
                edge = state_graph.edges[edge_key]
                total_cost += edge.cost
        
        return total_cost
    
    def _path_to_actions(
        self,
        state_graph: MultiDeviceStateGraph,
        path: List[str],
        devices: List[AgentProfile]
    ) -> List[Dict[str, Any]]:
        """
        Convert graph path to plan actions.
        
        :param state_graph: State graph
        :param path: List of node IDs
        :param devices: Available devices
        :return: List of action dictionaries
        """
        actions = []
        
        for i in range(len(path) - 1):
            from_node_id = path[i]
            to_node_id = path[i + 1]
            
            from_node = state_graph.nodes[from_node_id]
            to_node = state_graph.nodes[to_node_id]
            
            edge_key = (from_node_id, to_node_id)
            if edge_key in state_graph.edges:
                edge = state_graph.edges[edge_key]
                
                action = {
                    "action": edge.action,
                    "parameters": {
                        "from": from_node_id,
                        "to": to_node_id,
                        "device": from_node.device_id or to_node.device_id or (devices[0].device_id if devices else None)
                    },
                    "source": "graph",
                    "cost": edge.cost,
                    "probability": edge.probability
                }
                
                # Add task-specific parameters if applicable
                if from_node.task_id:
                    action["parameters"]["task"] = from_node.task_id
                
                actions.append(action)
        
        return actions
    
    def _identify_start_nodes(
        self,
        state_graph: MultiDeviceStateGraph,
        problem: PlanningProblem,
        devices: List[AgentProfile]
    ) -> List[str]:
        """
        Identify starting nodes from problem initial state.
        
        :param state_graph: State graph
        :param problem: Planning problem
        :param devices: Available devices
        :return: List of start node IDs
        """
        start_nodes = []
        initial_state = problem.initial_state
        
        # Find nodes matching initial state
        available_devices = initial_state.get("devices_available", [])
        
        for device_id in available_devices:
            # Look for IDLE device states
            node_id = f"device_{device_id}_idle"
            if node_id in state_graph.nodes:
                start_nodes.append(node_id)
        
        # If no specific start nodes found, use first available device
        if not start_nodes and devices:
            device_id = devices[0].device_id
            node_id = f"device_{device_id}_idle"
            if node_id in state_graph.nodes:
                start_nodes.append(node_id)
        
        return start_nodes
    
    def _identify_goal_nodes(
        self,
        state_graph: MultiDeviceStateGraph,
        problem: PlanningProblem,
        devices: List[AgentProfile]
    ) -> List[str]:
        """
        Identify goal nodes from problem goal state.
        
        :param state_graph: State graph
        :param problem: Planning problem
        :param devices: Available devices
        :return: List of goal node IDs
        """
        goal_nodes = []
        goal = problem.goal
        
        # Find nodes matching goal requirements
        required_devices = goal.get("devices_needed", [])
        required_capabilities = goal.get("required_capabilities", [])
        
        # Look for device states with required capabilities
        for node_id, node in state_graph.nodes.items():
            if node.node_type.value == "device_state":
                node_capabilities = node.metadata.get("capabilities", [])
                
                # Check if device matches requirements
                device_match = not required_devices or node.device_id in required_devices
                capability_match = not required_capabilities or any(
                    cap in node_capabilities for cap in required_capabilities
                )
                
                if device_match and capability_match:
                    goal_nodes.append(node_id)
        
        # If no specific goal nodes found, use task completion states
        if not goal_nodes:
            for node_id, node in state_graph.nodes.items():
                if node.node_type.value == "task_state" and node.state == "completed":
                    goal_nodes.append(node_id)
        
        return goal_nodes
    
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

