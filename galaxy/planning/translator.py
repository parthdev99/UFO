"""
Plan Translator

Converts classical plans to TaskConstellation DAGs.
Maps planner actions to TaskStars and generates dependencies.
"""

import logging
import uuid
from typing import Dict, List, Optional, Any

from galaxy.constellation import TaskConstellation
from galaxy.constellation.task_star import TaskStar
from galaxy.constellation.task_star_line import TaskStarLine
from galaxy.constellation.enums import DependencyType, TaskPriority
from galaxy.planning.planner import Plan
from galaxy.client.components.types import AgentProfile

logger = logging.getLogger(__name__)


class PlanTranslator:
    """
    Translates classical plans to TaskConstellation DAGs.
    
    Converts planner actions into TaskStars and generates
    appropriate dependencies based on action ordering.
    """
    
    def __init__(self):
        """Initialize plan translator"""
        self.logger = logging.getLogger(__name__)
    
    def to_constellation(
        self,
        plan: Plan,
        devices: List[AgentProfile],
        constellation_name: Optional[str] = None
    ) -> TaskConstellation:
        """
        Convert classical plan to TaskConstellation DAG.
        
        :param plan: Classical plan to translate
        :param devices: Available device profiles
        :param constellation_name: Optional name for constellation
        :return: TaskConstellation instance
        """
        constellation = TaskConstellation(name=constellation_name)
        
        # Create device mapping
        device_map = {d.device_id: d for d in devices}
        
        # Convert actions to tasks
        tasks = []
        task_map = {}  # Map action indices to task IDs
        
        for i, action in enumerate(plan.actions):
            task = self._action_to_task(action, i, device_map)
            tasks.append(task)
            task_map[i] = task.task_id
        
        # Add tasks to constellation
        for task in tasks:
            constellation.add_task(task)
        
        # Generate dependencies based on action ordering
        dependencies = self._generate_dependencies(plan.actions, task_map)
        
        # Add dependencies to constellation
        for dep in dependencies:
            constellation.add_dependency(dep)
        
        # Update metadata
        constellation.update_metadata({
            "planning_method": plan.metadata.get("method", "unknown"),
            "plan_cost": plan.cost,
            "plan_metadata": plan.metadata
        })
        
        return constellation
    
    def _action_to_task(
        self,
        action: Dict[str, Any],
        action_index: int,
        device_map: Dict[str, AgentProfile]
    ) -> TaskStar:
        """
        Convert a planner action to a TaskStar.
        
        :param action: Action dictionary
        :param action_index: Index of action in plan
        :param device_map: Mapping of device IDs to profiles
        :return: TaskStar instance
        """
        action_name = action.get("action", "unknown-action")
        parameters = action.get("parameters", {})
        
        # Extract device ID
        device_id = parameters.get("device") or parameters.get("device_id")
        if device_id and device_id not in device_map:
            # Use first available device as fallback
            device_id = list(device_map.keys())[0] if device_map else None
        
        # Generate task description from action
        description = self._generate_task_description(action_name, parameters)
        
        # Generate task name
        task_name = f"{action_name}-{action_index + 1}"
        
        # Create TaskStar
        task = TaskStar(
            task_id=f"task-{action_index + 1}",
            name=task_name,
            description=description,
            target_device_id=device_id,
            priority=TaskPriority.MEDIUM,
            task_data={
                "action": action_name,
                "parameters": parameters,
                "source": action.get("source", "planner")
            }
        )
        
        return task
    
    def _generate_task_description(
        self,
        action_name: str,
        parameters: Dict[str, Any]
    ) -> str:
        """
        Generate natural language task description from action.
        
        :param action_name: Name of the action
        :param parameters: Action parameters
        :return: Task description string
        """
        # Map action names to descriptions
        action_descriptions = {
            "assign-task": f"Assign task {parameters.get('task', 'task')} to device {parameters.get('device', 'device')}",
            "execute-task": f"Execute task {parameters.get('task', 'task')} on device {parameters.get('device', 'device')}",
            "complete-task": f"Complete task {parameters.get('task', 'task')} on device {parameters.get('device', 'device')}",
            "transfer-data": f"Transfer data {parameters.get('data', 'data')} from {parameters.get('from', 'source')} to {parameters.get('to', 'destination')}",
        }
        
        # Use predefined description or generate generic one
        if action_name in action_descriptions:
            return action_descriptions[action_name]
        else:
            # Generic description
            params_str = ", ".join(f"{k}={v}" for k, v in parameters.items())
            return f"Execute {action_name} with parameters: {params_str}"
    
    def _generate_dependencies(
        self,
        actions: List[Dict[str, Any]],
        task_map: Dict[int, str]
    ) -> List[TaskStarLine]:
        """
        Generate dependencies between tasks based on action ordering.
        
        :param actions: List of actions in plan
        :param task_map: Mapping of action indices to task IDs
        :return: List of TaskStarLine dependencies
        """
        dependencies = []
        
        # Create sequential dependencies (each action depends on previous)
        for i in range(1, len(actions)):
            from_task_id = task_map.get(i - 1)
            to_task_id = task_map.get(i)
            
            if from_task_id and to_task_id:
                # Check if there's a data dependency
                from_action = actions[i - 1]
                to_action = actions[i]
                
                # Check for data flow
                from_data = from_action.get("parameters", {}).get("data")
                to_data = to_action.get("parameters", {}).get("data")
                
                if from_data and to_data and from_data == to_data:
                    # Data dependency
                    condition = f"data-{from_data}-available"
                else:
                    # Sequential dependency
                    condition = None
                
                dependency = TaskStarLine(
                    from_task_id=from_task_id,
                    to_task_id=to_task_id,
                    dependency_type=DependencyType.UNCONDITIONAL,
                    condition_description=condition or f"Task {from_task_id} must complete before {to_task_id}"
                )
                
                dependencies.append(dependency)
        
        return dependencies
    
    def _detect_parallel_tasks(
        self,
        actions: List[Dict[str, Any]]
    ) -> List[List[int]]:
        """
        Detect tasks that can run in parallel.
        
        :param actions: List of actions
        :return: List of action index groups that can run in parallel
        """
        # Simple heuristic: tasks on different devices can run in parallel
        device_groups = {}
        
        for i, action in enumerate(actions):
            device_id = action.get("parameters", {}).get("device")
            if device_id:
                if device_id not in device_groups:
                    device_groups[device_id] = []
                device_groups[device_id].append(i)
        
        # Return groups of actions that can run in parallel
        # (actions on different devices)
        parallel_groups = []
        if len(device_groups) > 1:
            # Multiple devices - some tasks can be parallel
            for device_id, indices in device_groups.items():
                if len(indices) > 1:
                    parallel_groups.append(indices)
        
        return parallel_groups

