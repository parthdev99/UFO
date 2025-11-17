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
    
    def add_transition(
        self,
        from_node_id: str,
        to_node_id: str,
        action: str,
        precondition: Optional[str] = None,
        cost: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Add a transition edge between two nodes.
        
        :param from_node_id: Source node ID
        :param to_node_id: Target node ID
        :param action: Action that causes the transition
        :param precondition: Optional precondition for the transition
        :param cost: Cost of the transition (for pathfinding)
        :param metadata: Additional metadata
        """
        if from_node_id not in self.nodes:
            raise ValueError(f"Source node {from_node_id} not found")
        if to_node_id not in self.nodes:
            raise ValueError(f"Target node {to_node_id} not found")
        
        edge = StateEdge(
            from_node=from_node_id,
            to_node=to_node_id,
            action=action,
            precondition=precondition,
            cost=cost,
            metadata=metadata or {}
        )
        
        self.edges[(from_node_id, to_node_id)] = edge
        self.graph.add_edge(
            from_node_id,
            to_node_id,
            action=action,
            precondition=precondition,
            cost=cost,
            **edge.metadata
        )
    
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
        algorithm: str = "dijkstra"
    ) -> Optional[List[str]]:
        """
        Find optimal path between two nodes using pathfinding algorithm.
        
        :param start_node: Starting node ID
        :param goal_node: Goal node ID
        :param algorithm: Pathfinding algorithm ("dijkstra", "astar", "bfs")
        :return: List of node IDs representing the path, or None if no path exists
        """
        if start_node not in self.nodes or goal_node not in self.nodes:
            return None
        
        try:
            if algorithm == "dijkstra":
                path = nx.shortest_path(
                    self.graph,
                    start_node,
                    goal_node,
                    weight="cost"
                )
            elif algorithm == "astar":
                # A* requires a heuristic function
                def heuristic(u, v):
                    return 1.0  # Simple heuristic
                
                path = nx.astar_path(
                    self.graph,
                    start_node,
                    goal_node,
                    heuristic=heuristic,
                    weight="cost"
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
                    "metadata": edge.metadata
                }
                for edge in self.edges.values()
            ]
        }

