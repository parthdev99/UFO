"""
Trace Extractor

Extracts execution traces from Memory, Blackboard, and experience database
for skill extraction.
"""

import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

from galaxy.planning.skills.skill_abstraction import SkillAbstraction

logger = logging.getLogger(__name__)


class TraceExtractor:
    """
    Extracts execution traces from various sources for skill learning.
    
    Sources:
    - Memory: Agent-specific execution history
    - Blackboard: Shared multi-agent trajectories
    - Experience Database: Saved successful experiences (UFO²)
    """
    
    def __init__(self, skill_abstraction: Optional[SkillAbstraction] = None):
        """
        Initialize trace extractor.
        
        :param skill_abstraction: Skill abstraction instance to use
        """
        self.skill_abstraction = skill_abstraction or SkillAbstraction()
        self.logger = logging.getLogger(__name__)
    
    def extract_from_memory(
        self,
        memory_items: List[Any],
        application: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Extract execution traces from Memory items.
        
        :param memory_items: List of MemoryItem objects
        :param application: Application name (UFO²)
        :return: List of execution trace dictionaries
        """
        traces = []
        
        # Group memory items by session/task
        current_trace = {
            "actions": [],
            "initial_state": {},
            "final_state": {},
            "success": False,
            "application": application
        }
        
        for item in memory_items:
            # Extract action information
            action = item.get_value("action")
            arguments = item.get_value("arguments")
            results = item.get_value("results")
            step = item.get_value("step")
            
            if action:
                action_dict = {
                    "action": action,
                    "parameters": arguments or {},
                    "step": step
                }
                current_trace["actions"].append(action_dict)
            
            # Extract state information
            if step == 0 or not current_trace["initial_state"]:
                # First step = initial state
                current_trace["initial_state"] = self._extract_state_from_item(item)
            
            # Update final state
            current_trace["final_state"] = self._extract_state_from_item(item)
            
            # Check if task completed successfully
            if results:
                # Check if any result indicates success
                success = any(
                    getattr(r, "status", "").lower() == "success"
                    for r in results if hasattr(r, "status")
                )
                current_trace["success"] = success
        
        if current_trace["actions"]:
            traces.append(current_trace)
        
        return traces
    
    def extract_from_blackboard(
        self,
        blackboard: Any,
        application: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Extract execution traces from Blackboard trajectories.
        
        :param blackboard: Blackboard instance
        :param application: Application name (UFO²)
        :return: List of execution trace dictionaries
        """
        traces = []
        
        try:
            # Get trajectories from blackboard
            trajectories = blackboard.trajectories.content if hasattr(blackboard, "trajectories") else []
            
            # Group trajectories by request/session
            current_trace = {
                "actions": [],
                "initial_state": {},
                "final_state": {},
                "success": False,
                "application": application
            }
            
            for trajectory_item in trajectories:
                # Convert trajectory item to action
                trajectory_dict = trajectory_item.to_dict() if hasattr(trajectory_item, "to_dict") else {}
                
                action = trajectory_dict.get("action") or trajectory_dict.get("function")
                if action:
                    action_dict = {
                        "action": action,
                        "parameters": trajectory_dict.get("arguments", {}),
                        "step": trajectory_dict.get("step", len(current_trace["actions"]))
                    }
                    current_trace["actions"].append(action_dict)
                
                # Extract state
                if not current_trace["initial_state"]:
                    current_trace["initial_state"] = trajectory_dict
                current_trace["final_state"] = trajectory_dict
            
            if current_trace["actions"]:
                traces.append(current_trace)
        
        except Exception as e:
            self.logger.warning(f"Failed to extract from blackboard: {e}")
        
        return traces
    
    def extract_from_experience_db(
        self,
        experience_db_path: Path,
        application: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Extract execution traces from experience database (UFO²).
        
        :param experience_db_path: Path to experience database directory
        :param application: Application name
        :return: List of execution trace dictionaries
        """
        traces = []
        
        try:
            if not experience_db_path.exists():
                self.logger.warning(f"Experience database not found: {experience_db_path}")
                return traces
            
            # Look for experience files (JSON format)
            experience_files = list(experience_db_path.glob("*.json"))
            
            for exp_file in experience_files:
                try:
                    import json
                    with open(exp_file, 'r') as f:
                        experience_data = json.load(f)
                    
                    # Convert experience to trace format
                    trace = {
                        "actions": experience_data.get("actions", []),
                        "initial_state": experience_data.get("initial_state", {}),
                        "final_state": experience_data.get("final_state", {}),
                        "success": experience_data.get("success", True),
                        "application": application or experience_data.get("application"),
                        "task_description": experience_data.get("task_description", ""),
                        "goal": experience_data.get("goal", "")
                    }
                    
                    traces.append(trace)
                
                except Exception as e:
                    self.logger.warning(f"Failed to load experience from {exp_file}: {e}")
        
        except Exception as e:
            self.logger.warning(f"Failed to extract from experience database: {e}")
        
        return traces
    
    def extract_all(
        self,
        memory_items: Optional[List[Any]] = None,
        blackboard: Optional[Any] = None,
        experience_db_path: Optional[Path] = None,
        application: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Extract traces from all available sources.
        
        :param memory_items: Memory items (UFO²/³)
        :param blackboard: Blackboard instance (UFO²/³)
        :param experience_db_path: Experience database path (UFO²)
        :param application: Application name
        :return: Combined list of execution traces
        """
        all_traces = []
        
        # Extract from memory
        if memory_items:
            memory_traces = self.extract_from_memory(memory_items, application)
            all_traces.extend(memory_traces)
            self.logger.info(f"Extracted {len(memory_traces)} traces from memory")
        
        # Extract from blackboard
        if blackboard:
            blackboard_traces = self.extract_from_blackboard(blackboard, application)
            all_traces.extend(blackboard_traces)
            self.logger.info(f"Extracted {len(blackboard_traces)} traces from blackboard")
        
        # Extract from experience database
        if experience_db_path:
            experience_traces = self.extract_from_experience_db(experience_db_path, application)
            all_traces.extend(experience_traces)
            self.logger.info(f"Extracted {len(experience_traces)} traces from experience database")
        
        return all_traces
    
    def _extract_state_from_item(self, item: Any) -> Dict[str, Any]:
        """Extract state information from memory item"""
        state = {}
        
        if hasattr(item, "to_dict"):
            item_dict = item.to_dict()
            # Extract relevant state fields
            state_fields = ["observation", "screenshot", "status", "device_id", "application"]
            for field in state_fields:
                if field in item_dict:
                    state[field] = item_dict[field]
        
        return state

