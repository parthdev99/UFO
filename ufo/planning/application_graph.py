"""
Application State Graph for UFO²

Graph representation of application states and transitions for planning.
Builds UTG (UI Transition Graph) from AppPuppeteer UITree.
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
    
    def build_from_ui_tree(
        self,
        ui_tree: Dict[str, Any],
        application: str,
        current_screen: Optional[str] = None
    ) -> None:
        """
        Build UTG from AppPuppeteer UITree.
        
        Models UI elements and screen transitions:
        - UI elements (buttons, forms, dialogs) as nodes
        - Screen states (different views/screens in the app)
        - Transitions between screens via UI interactions
        
        :param ui_tree: UITree dictionary from AppPuppeteer
        :param application: Application name
        :param current_screen: Current screen/state identifier
        """
        if not ui_tree or "error" in ui_tree:
            self.logger.warning(f"Invalid UI tree for {application}")
            return
        
        # Identify current screen
        screen_id = current_screen or f"{application}_main"
        screen_node_id = self.add_screen_state(
            screen_id,
            f"{application} Screen",
            application=application,
            metadata={"current": True}
        )
        
        # Extract interactive UI elements and build graph
        self._process_ui_tree_node(
            ui_tree,
            screen_node_id,
            application,
            parent_element_id=None
        )
        
        self.logger.info(f"Built UTG from UITree: {len(self.nodes)} nodes, {len(self.edges)} edges")
    
    def _process_ui_tree_node(
        self,
        node: Dict[str, Any],
        screen_id: str,
        application: str,
        parent_element_id: Optional[str]
    ) -> Optional[str]:
        """
        Recursively process UITree node and add to graph.
        
        :param node: UITree node dictionary
        :param screen_id: Current screen node ID
        :param application: Application name
        :param parent_element_id: Parent element node ID (for hierarchy)
        :return: Element node ID if created, None otherwise
        """
        if not node:
            return None
        
        node_id = node.get("id")
        node_name = node.get("name", "")
        control_type = node.get("control_type", "")
        
        # Only add interactive elements as nodes
        interactive_types = [
            "Button", "MenuItem", "TabItem", "Hyperlink", "Edit", 
            "ComboBox", "List", "TreeItem", "CheckBox", "RadioButton"
        ]
        
        element_node_id = None
        
        # Add interactive UI elements as nodes
        if control_type in interactive_types and node_name:
            element_node_id = self.add_ui_element(
                element_id=node_id or f"element_{len(self.nodes)}",
                element_type=control_type.lower(),
                element_name=node_name,
                screen_id=screen_id,
                metadata={
                    "control_type": control_type,
                    "rectangle": node.get("rectangle", {}),
                    "relative_rectangle": node.get("relative_rectangle", {}),
                    "level": node.get("level", 0)
                }
            )
            
            # Add transition from screen to element (interaction available)
            if screen_id in self.nodes and element_node_id in self.nodes:
                action_name = f"interact_{control_type.lower()}_{node_name[:20].replace(' ', '_')}"
                self.add_transition(
                    screen_id,
                    element_node_id,
                    action_name,
                    cost=0.5,
                    metadata={"interaction_type": "click" if control_type == "Button" else "interact"}
                )
            
            # Add transition back to screen (after interaction)
            if element_node_id and screen_id in self.nodes:
                self.add_transition(
                    element_node_id,
                    screen_id,
                    f"return_to_{screen_id}",
                    cost=0.3,
                    metadata={"interaction_type": "return"}
                )
        
        # Process children recursively
        children = node.get("children", [])
        for child in children:
            child_element_id = self._process_ui_tree_node(
                child,
                screen_id,
                application,
                element_node_id or parent_element_id
            )
            
            # Add transitions between related elements (navigation)
            if element_node_id and child_element_id:
                self.add_transition(
                    element_node_id,
                    child_element_id,
                    f"navigate_to_{child.get('name', 'child')[:20].replace(' ', '_')}",
                    cost=0.4,
                    metadata={"interaction_type": "navigate"}
                )
        
        return element_node_id
    
    def add_screen_transition(
        self,
        from_screen: str,
        to_screen: str,
        action: str,
        ui_element: Optional[str] = None,
        cost: float = 1.0
    ) -> None:
        """
        Add transition between application screens.
        
        Models screen transitions like:
        - Excel: Home → Insert → Charts
        - Word: Document → Review → Comments
        
        :param from_screen: Source screen ID
        :param to_screen: Target screen ID
        :param action: Action that causes transition
        :param ui_element: UI element that triggers transition (optional)
        :param cost: Transition cost
        """
        from_node_id = f"screen_{from_screen}"
        to_node_id = f"screen_{to_screen}"
        
        if from_node_id not in self.nodes:
            self.add_screen_state(from_screen, f"Screen: {from_screen}")
        if to_node_id not in self.nodes:
            self.add_screen_state(to_screen, f"Screen: {to_screen}")
        
        metadata = {}
        if ui_element:
            metadata["trigger_element"] = ui_element
        
        self.add_transition(
            from_node_id,
            to_node_id,
            action,
            cost=cost,
            metadata=metadata
        )
    
    def get_screen_elements(self, screen_id: str) -> List[str]:
        """
        Get all UI element nodes for a given screen.
        
        :param screen_id: Screen node ID
        :return: List of UI element node IDs
        """
        elements = []
        screen_node_id = f"screen_{screen_id}"
        
        for node_id, node in self.nodes.items():
            if (node.node_type == NodeType.UI_ELEMENT and 
                node.metadata.get("screen_id") == screen_node_id):
                elements.append(node_id)
        
        return elements
    
    def find_path_to_element(
        self,
        start_screen: str,
        target_element_name: str,
        algorithm: str = "astar"
    ) -> Optional[List[str]]:
        """
        Find path from screen to specific UI element.
        
        :param start_screen: Starting screen ID
        :param target_element_name: Target element name to find
        :param algorithm: Pathfinding algorithm
        :return: Path as list of node IDs
        """
        start_node_id = f"screen_{start_screen}"
        
        # Find target element
        target_node_id = None
        for node_id, node in self.nodes.items():
            if (node.node_type == NodeType.UI_ELEMENT and
                target_element_name.lower() in node.metadata.get("element_name", "").lower()):
                target_node_id = node_id
                break
        
        if not target_node_id or start_node_id not in self.nodes:
            return None
        
        return self.find_path(start_node_id, target_node_id, algorithm=algorithm)

