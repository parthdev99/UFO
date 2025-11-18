"""
Multi-Device State Graph (MDSG) Builder

Implements Agent+P-style UI Transition Graph but for multi-device orchestration.
Builds a graph representation of device states, task states, and transitions
to enable pathfinding algorithms for optimal task sequences.
"""

import logging
from typing import Dict, List, Optional, Set, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    nx = None
    HAS_NETWORKX = False

from galaxy.client.components.types import AgentProfile, DeviceStatus
from galaxy.constellation.enums import TaskStatus

logger = logging.getLogger(__name__)


class NodeType(Enum):
    """Types of nodes in the state graph"""
    DEVICE_STATE = "device_state"
    TASK_STATE = "task_state"
    DATA_STATE = "data_state"
    UI_ELEMENT = "ui_element"  # UI elements like buttons, forms, dialogs
    SCREEN_STATE = "screen_state"  # Application screens/states


@dataclass
class StateNode:
    """Represents a node in the state graph"""
    node_id: str
    node_type: NodeType
    label: str
    device_id: Optional[str] = None
    task_id: Optional[str] = None
    state: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StateEdge:
    """Represents an edge (transition) in the state graph"""
    from_node: str
    to_node: str
    action: str
    precondition: Optional[str] = None
    cost: float = 1.0
    probability: float = 1.0  # Transition probability based on execution history
    weight: float = 1.0  # Edge weight for pathfinding (inverse of probability * cost)
    metadata: Dict[str, Any] = field(default_factory=dict)


class MultiDeviceStateGraph:
    """
    Multi-Device State Graph for planning.
    
    Similar to Agent+P's UTG but for multi-device orchestration:
    - Nodes: Device states (IDLE, BUSY) + Task states (PENDING, RUNNING, COMPLETED)
    - Edges: State transitions + task dependencies + device capabilities
    - Enables pathfinding algorithms for optimal task sequences
    """
    
    def __init__(self):
        """Initialize the state graph"""
        if not HAS_NETWORKX:
            raise ImportError(
                "networkx is required for state graph. Install with: pip install networkx"
            )
        
        self.graph = nx.DiGraph()
        self.nodes: Dict[str, StateNode] = {}
        self.edges: Dict[Tuple[str, str], StateEdge] = {}
        self.transition_history: Dict[Tuple[str, str], List[bool]] = {}  # Track transition success/failure
        self.logger = logging.getLogger(__name__)
    
    def add_device_state(
        self,
        device_id: str,
        status: DeviceStatus,
        capabilities: List[str],
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a device state node to the graph.
        
        :param device_id: Device identifier
        :param status: Current device status
        :param capabilities: Device capabilities
        :param metadata: Additional metadata
        :return: Node ID
        """
        node_id = f"device_{device_id}_{status.value}"
        node = StateNode(
            node_id=node_id,
            node_type=NodeType.DEVICE_STATE,
            label=f"{device_id}:{status.value}",
            device_id=device_id,
            state=status.value,
            metadata={
                "capabilities": capabilities,
                **(metadata or {})
            }
        )
        
        self.nodes[node_id] = node
        self.graph.add_node(node_id, **node.metadata)
        return node_id
    
    def add_task_state(
        self,
        task_id: str,
        status: TaskStatus,
        device_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a task state node to the graph.
        
        :param task_id: Task identifier
        :param status: Current task status
        :param device_id: Assigned device ID
        :param metadata: Additional metadata
        :return: Node ID
        """
        node_id = f"task_{task_id}_{status.value}"
        node = StateNode(
            node_id=node_id,
            node_type=NodeType.TASK_STATE,
            label=f"{task_id}:{status.value}",
            task_id=task_id,
            device_id=device_id,
            state=status.value,
            metadata=metadata or {}
        )
        
        self.nodes[node_id] = node
        self.graph.add_node(node_id, **node.metadata)
        return node_id
    
    def add_ui_element(
        self,
        element_id: str,
        element_type: str,
        element_name: str,
        screen_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a UI element node to the graph (for UFO² application-specific planning).
        
        :param element_id: Unique identifier for the UI element
        :param element_type: Type of element (button, form, dialog, etc.)
        :param element_name: Name/label of the element
        :param screen_id: Optional screen/state this element belongs to
        :param metadata: Additional metadata (visibility, accessibility, etc.)
        :return: Node ID
        """
        node_id = f"ui_{element_id}"
        node = StateNode(
            node_id=node_id,
            node_type=NodeType.UI_ELEMENT,
            label=f"{element_type}:{element_name}",
            device_id=screen_id,  # Reuse device_id field for screen_id
            state=element_type,
            metadata={
                "element_type": element_type,
                "element_name": element_name,
                "screen_id": screen_id,
                **(metadata or {})
            }
        )
        
        self.nodes[node_id] = node
        self.graph.add_node(node_id, **node.metadata)
        return node_id
    
    def add_screen_state(
        self,
        screen_id: str,
        screen_name: str,
        application: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a screen/application state node to the graph.
        
        :param screen_id: Unique identifier for the screen
        :param screen_name: Name/description of the screen
        :param application: Application this screen belongs to
        :param metadata: Additional metadata
        :return: Node ID
        """
        node_id = f"screen_{screen_id}"
        node = StateNode(
            node_id=node_id,
            node_type=NodeType.SCREEN_STATE,
            label=f"{screen_name}",
            device_id=application,  # Reuse device_id field for application
            state=screen_name,
            metadata={
                "screen_name": screen_name,
                "application": application,
                **(metadata or {})
            }
        )
        
        self.nodes[node_id] = node
        self.graph.add_node(node_id, **node.metadata)
        return node_id
    
    def add_transition(
        self,
        from_node_id: str,
        to_node_id: str,
        action: str,
        precondition: Optional[str] = None,
        cost: float = 1.0,
        probability: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Add a transition edge between two nodes with weighted cost and probability.
        
        :param from_node_id: Source node ID
        :param to_node_id: Target node ID
        :param action: Action that causes the transition
        :param precondition: Optional precondition for the transition
        :param cost: Cost of the transition (for pathfinding)
        :param probability: Transition probability (auto-calculated from history if None)
        :param metadata: Additional metadata
        """
        if from_node_id not in self.nodes:
            raise ValueError(f"Source node {from_node_id} not found")
        if to_node_id not in self.nodes:
            raise ValueError(f"Target node {to_node_id} not found")
        
        # Calculate probability from history if not provided
        edge_key = (from_node_id, to_node_id)
        if probability is None:
            probability = self._calculate_transition_probability(edge_key)
        
        # Calculate weight: inverse of (probability * cost)
        # Higher probability and lower cost = lower weight (preferred path)
        weight = cost / max(probability, 0.01)  # Avoid division by zero
        
        edge = StateEdge(
            from_node=from_node_id,
            to_node=to_node_id,
            action=action,
            precondition=precondition,
            cost=cost,
            probability=probability,
            weight=weight,
            metadata=metadata or {}
        )
        
        self.edges[edge_key] = edge
        self.graph.add_edge(
            from_node_id,
            to_node_id,
            action=action,
            precondition=precondition,
            cost=cost,
            probability=probability,
            weight=weight,
            **edge.metadata
        )
    
    def _calculate_transition_probability(self, edge_key: Tuple[str, str]) -> float:
        """
        Calculate transition probability from execution history.
        
        :param edge_key: (from_node, to_node) tuple
        :return: Probability value between 0.0 and 1.0
        """
        if edge_key not in self.transition_history:
            return 1.0  # Default probability for untested transitions
        
        history = self.transition_history[edge_key]
        if not history:
            return 1.0
        
        # Probability = success rate
        success_count = sum(1 for success in history if success)
        return success_count / len(history)
    
    def record_transition(
        self,
        from_node_id: str,
        to_node_id: str,
        success: bool
    ) -> None:
        """
        Record a transition execution result for probability calculation.
        
        :param from_node_id: Source node ID
        :param to_node_id: Target node ID
        :param success: Whether the transition succeeded
        """
        edge_key = (from_node_id, to_node_id)
        if edge_key not in self.transition_history:
            self.transition_history[edge_key] = []
        
        self.transition_history[edge_key].append(success)
        
        # Keep only recent history (last 100 transitions)
        if len(self.transition_history[edge_key]) > 100:
            self.transition_history[edge_key] = self.transition_history[edge_key][-100:]
        
        # Update edge probability and weight if edge exists
        if edge_key in self.edges:
            new_probability = self._calculate_transition_probability(edge_key)
            self.edges[edge_key].probability = new_probability
            self.edges[edge_key].weight = self.edges[edge_key].cost / max(new_probability, 0.01)
            
            # Update graph edge attributes
            if self.graph.has_edge(from_node_id, to_node_id):
                self.graph[from_node_id][to_node_id]['probability'] = new_probability
                self.graph[from_node_id][to_node_id]['weight'] = self.edges[edge_key].weight
    
    def build_from_devices(
        self,
        devices: List[AgentProfile],
        tasks: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Build state graph from device profiles and optional tasks.
        
        :param devices: List of device profiles
        :param tasks: Optional list of task definitions
        """
        # Add device state nodes
        for device in devices:
            if device.status in [DeviceStatus.IDLE, DeviceStatus.BUSY, DeviceStatus.CONNECTED]:
                self.add_device_state(
                    device.device_id,
                    device.status,
                    device.capabilities,
                    device.metadata
                )
        
        # Add task state nodes if provided
        if tasks:
            for task in tasks:
                task_id = task.get("task_id", f"task_{len(self.nodes)}")
                status = TaskStatus.PENDING
                device_id = task.get("target_device_id")
                
                self.add_task_state(task_id, status, device_id, task.get("metadata"))
        
        # Add transitions between device states
        for device in devices:
            device_node_id = f"device_{device.device_id}_{device.status.value}"
            
            # Transition: IDLE -> BUSY (when task assigned)
            if device.status == DeviceStatus.IDLE:
                idle_node = f"device_{device.device_id}_idle"
                busy_node = f"device_{device.device_id}_busy"
                if idle_node in self.nodes and busy_node in self.nodes:
                    self.add_transition(
                        idle_node,
                        busy_node,
                        "assign_task",
                        cost=0.5
                    )
            
            # Transition: BUSY -> IDLE (when task completes)
            if device.status == DeviceStatus.BUSY:
                busy_node = f"device_{device.device_id}_busy"
                idle_node = f"device_{device.device_id}_idle"
                if busy_node in self.nodes and idle_node in self.nodes:
                    self.add_transition(
                        busy_node,
                        idle_node,
                        "complete_task",
                        cost=0.5
                    )
    
    def find_path(
        self,
        start_node: str,
        goal_node: str,
        algorithm: str = "dijkstra",
        use_weight: bool = True
    ) -> Optional[List[str]]:
        """
        Find optimal path between two nodes using pathfinding algorithm.
        
        :param start_node: Starting node ID
        :param goal_node: Goal node ID
        :param algorithm: Pathfinding algorithm ("dijkstra", "astar", "bfs")
        :param use_weight: Whether to use weight (probability-adjusted) instead of cost
        :return: List of node IDs representing the path, or None if no path exists
        """
        if start_node not in self.nodes or goal_node not in self.nodes:
            return None
        
        try:
            weight_key = "weight" if use_weight else "cost"
            
            if algorithm == "dijkstra":
                path = nx.shortest_path(
                    self.graph,
                    start_node,
                    goal_node,
                    weight=weight_key
                )
            elif algorithm == "astar":
                # A* requires a heuristic function
                def heuristic(u, v):
                    return 1.0  # Simple heuristic (will be enhanced in graph_planner)
                
                path = nx.astar_path(
                    self.graph,
                    start_node,
                    goal_node,
                    heuristic=heuristic,
                    weight=weight_key
                )
            elif algorithm == "bfs":
                path = nx.shortest_path(
                    self.graph,
                    start_node,
                    goal_node
                )
            else:
                raise ValueError(f"Unknown algorithm: {algorithm}")
            
            return path
        except nx.NetworkXNoPath:
            return None
    
    def find_multi_goal_path(
        self,
        start_node: str,
        goal_nodes: List[str],
        algorithm: str = "dijkstra",
        use_weight: bool = True
    ) -> Optional[Dict[str, List[str]]]:
        """
        Find paths to multiple goal nodes (handles multiple objectives).
        
        :param start_node: Starting node ID
        :param goal_nodes: List of goal node IDs
        :param algorithm: Pathfinding algorithm
        :param use_weight: Whether to use weight instead of cost
        :return: Dictionary mapping goal nodes to paths, or None if no paths exist
        """
        paths = {}
        for goal_node in goal_nodes:
            path = self.find_path(start_node, goal_node, algorithm, use_weight)
            if path:
                paths[goal_node] = path
        
        return paths if paths else None
    
    def get_ready_tasks(self) -> List[str]:
        """
        Get list of task nodes that are ready to execute (all dependencies satisfied).
        
        :return: List of ready task node IDs
        """
        ready_tasks = []
        
        for node_id, node in self.nodes.items():
            if node.node_type == NodeType.TASK_STATE and node.state == TaskStatus.PENDING.value:
                # Check if all incoming edges (dependencies) are satisfied
                incoming = list(self.graph.predecessors(node_id))
                if not incoming or all(
                    self.nodes[pred].state in [
                        TaskStatus.COMPLETED.value,
                        "completed"
                    ]
                    for pred in incoming
                    if pred in self.nodes
                ):
                    ready_tasks.append(node_id)
        
        return ready_tasks
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert graph to dictionary representation"""
        return {
            "nodes": {
                node_id: {
                    "type": node.node_type.value,
                    "label": node.label,
                    "device_id": node.device_id,
                    "task_id": node.task_id,
                    "state": node.state,
                    "metadata": node.metadata
                }
                for node_id, node in self.nodes.items()
            },
            "edges": [
                {
                    "from": edge.from_node,
                    "to": edge.to_node,
                    "action": edge.action,
                    "precondition": edge.precondition,
                    "cost": edge.cost,
                    "probability": edge.probability,
                    "weight": edge.weight,
                    "metadata": edge.metadata
                }
                for edge in self.edges.values()
            ],
            "transition_history": {
                f"{from_node}->{to_node}": {
                    "total": len(history),
                    "successes": sum(1 for s in history if s),
                    "failures": sum(1 for s in history if not s),
                    "probability": self._calculate_transition_probability((from_node, to_node))
                }
                for (from_node, to_node), history in self.transition_history.items()
            }
        }

