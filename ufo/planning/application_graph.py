"""
Application State Graph for UFO²

Graph representation of application states and transitions for planning.
"""

import logging
from typing import Dict, List, Optional, Any

# Reuse Galaxy's state graph with application-specific adaptations
from galaxy.planning.state_graph import MultiDeviceStateGraph, NodeType, StateNode

logger = logging.getLogger(__name__)


class ApplicationStateGraph(MultiDeviceStateGraph):
    """
    Application state graph for UFO².
    
    Extends MultiDeviceStateGraph to model:
    - Application states (CLOSED, OPEN, ACTIVE)
    - Application transitions (open, activate, close)
    - Data flow between applications
    """
    
    def build_from_applications(
        self,
        applications: List[Dict[str, Any]],
        open_applications: Optional[List[str]] = None
    ) -> None:
        """
        Build state graph from application information.
        
        :param applications: List of available applications
        :param open_applications: Currently open applications
        """
        open_apps = open_applications or []
        
        # Add application state nodes
        for app in applications:
            app_name = app.get("name", "unknown")
            app_state = "OPEN" if app_name in open_apps else "CLOSED"
            
            # Add CLOSED state
            self.add_application_state(app_name, "CLOSED")
            
            # Add OPEN state
            self.add_application_state(app_name, "OPEN")
            
            # Add ACTIVE state
            self.add_application_state(app_name, "ACTIVE")
            
            # Add transitions
            # CLOSED -> OPEN
            closed_node = f"app_{app_name}_CLOSED"
            open_node = f"app_{app_name}_OPEN"
            if closed_node in self.nodes and open_node in self.nodes:
                self.add_transition(
                    closed_node,
                    open_node,
                    f"open_{app_name}",
                    cost=1.0
                )
            
            # OPEN -> ACTIVE
            active_node = f"app_{app_name}_ACTIVE"
            if open_node in self.nodes and active_node in self.nodes:
                self.add_transition(
                    open_node,
                    active_node,
                    f"activate_{app_name}",
                    cost=0.5
                )
            
            # ACTIVE -> OPEN (when switching apps)
            if active_node in self.nodes and open_node in self.nodes:
                self.add_transition(
                    active_node,
                    open_node,
                    f"deactivate_{app_name}",
                    cost=0.5
                )
    
    def add_application_state(
        self,
        app_name: str,
        state: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add an application state node.
        
        :param app_name: Application name
        :param state: Application state (CLOSED, OPEN, ACTIVE)
        :param metadata: Additional metadata
        :return: Node ID
        """
        node_id = f"app_{app_name}_{state}"
        node = StateNode(
            node_id=node_id,
            node_type=NodeType.DEVICE_STATE,  # Reuse device state type
            label=f"{app_name}:{state}",
            device_id=app_name,  # Use app_name as device_id
            state=state,
            metadata=metadata or {}
        )
        
        self.nodes[node_id] = node
        self.graph.add_node(node_id, **node.metadata)
        return node_id

