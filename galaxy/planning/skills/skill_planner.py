"""
Skill-Augmented Planner

Plans at skill level first, then grounds to actions.
Uses skills to reduce action search space (SA-MCTS approach).
"""

import logging
from typing import Dict, List, Optional, Any

from galaxy.planning.skills.skill_types import Skill, SkillType
from galaxy.planning.skills.skill_library import SkillLibrary
from galaxy.planning.planner import Plan
from galaxy.planning.problem import PlanningProblem
from galaxy.client.components.types import AgentProfile

logger = logging.getLogger(__name__)


class SkillPlanner:
    """
    Planner that uses hierarchical skills for efficient planning.
    
    Workflow:
    1. Identify applicable skills from library
    2. Plan at skill level (meta -> core -> execution)
    3. Ground skills to concrete actions
    4. Optimize action sequence
    """
    
    def __init__(self, skill_library: Optional[SkillLibrary] = None):
        """
        Initialize skill planner.
        
        :param skill_library: Skill library to use
        """
        self.skill_library = skill_library or SkillLibrary()
        self.logger = logging.getLogger(__name__)
    
    async def plan_with_skills(
        self,
        problem: PlanningProblem,
        devices: List[AgentProfile],
        min_success_rate: float = 0.7
    ) -> Optional[Plan]:
        """
        Generate plan using skill hierarchy.
        
        :param problem: Planning problem
        :param devices: Available devices
        :param min_success_rate: Minimum skill success rate to consider
        :return: Plan with skill-grounded actions
        """
        try:
            # Step 1: Find applicable skills
            applicable_skills = self._find_applicable_skills(problem, devices, min_success_rate)
            
            if not applicable_skills:
                self.logger.warning("No applicable skills found, falling back to action-level planning")
                return None
            
            # Step 2: Plan at skill level
            skill_plan = self._plan_at_skill_level(problem, applicable_skills)
            
            if not skill_plan:
                return None
            
            # Step 3: Ground skills to actions
            grounded_actions = self._ground_skills_to_actions(skill_plan, problem, devices)
            
            # Step 4: Create plan
            plan = Plan(
                actions=grounded_actions,
                cost=len(grounded_actions),
                metadata={
                    "method": "skill_augmented",
                    "skills_used": [s.skill_id for s in skill_plan],
                    "skill_count": len(skill_plan)
                }
            )
            
            return plan
            
        except Exception as e:
            self.logger.error(f"Skill planning failed: {e}", exc_info=True)
            return None
    
    def _find_applicable_skills(
        self,
        problem: PlanningProblem,
        devices: List[AgentProfile],
        min_success_rate: float
    ) -> Dict[SkillType, List[Skill]]:
        """
        Find skills applicable to the problem.
        
        :param problem: Planning problem
        :param devices: Available devices
        :param min_success_rate: Minimum success rate
        :return: Dictionary mapping skill types to applicable skills
        """
        applicable = {
            SkillType.EXECUTION: [],
            SkillType.CORE: [],
            SkillType.META: []
        }
        
        # Extract requirements from problem
        goal = problem.goal
        required_capabilities = goal.get("required_capabilities", [])
        devices_needed = goal.get("devices_needed", [])
        
        # Get device capabilities
        device_capabilities = []
        for device in devices:
            if device.device_id in devices_needed or not devices_needed:
                device_capabilities.extend(device.capabilities)
        
        # Find skills by type, starting with meta (highest level)
        for skill_type in [SkillType.META, SkillType.CORE, SkillType.EXECUTION]:
            skills = self.skill_library.find_skills(
                skill_type=skill_type,
                required_capabilities=required_capabilities or device_capabilities,
                min_success_rate=min_success_rate,
                limit=10  # Top 10 skills per type
            )
            
            # Filter by preconditions matching initial state
            initial_state = problem.initial_state
            filtered_skills = [
                s for s in skills
                if self._preconditions_satisfied(s, initial_state)
            ]
            
            applicable[skill_type] = filtered_skills
        
        return applicable
    
    def _preconditions_satisfied(self, skill: Skill, state: Dict[str, Any]) -> bool:
        """Check if skill preconditions are satisfied by state"""
        if not skill.preconditions:
            return True  # No preconditions = always applicable
        
        # Simple matching: check if state contains required predicates
        # Full implementation would use proper predicate matching
        for precondition in skill.preconditions:
            # Simplified: check if precondition key exists in state
            precondition_key = precondition.strip("()").split()[0] if precondition.startswith("(") else precondition
            if precondition_key not in state:
                return False
        
        return True
    
    def _plan_at_skill_level(
        self,
        problem: PlanningProblem,
        applicable_skills: Dict[SkillType, List[Skill]]
    ) -> List[Skill]:
        """
        Plan at skill level (meta -> core -> execution).
        
        :param problem: Planning problem
        :param applicable_skills: Applicable skills by type
        :return: Ordered list of skills to execute
        """
        skill_plan = []
        goal = problem.goal
        
        # Try to find meta skill that matches goal
        meta_skills = applicable_skills[SkillType.META]
        if meta_skills:
            # Use best matching meta skill
            best_meta = meta_skills[0]  # Already sorted by success rate
            skill_plan.append(best_meta)
            
            # Expand meta skill into component skills
            components = self.skill_library.get_composition(best_meta.skill_id)
            skill_plan.extend(components)
        else:
            # No meta skill, use core skills
            core_skills = applicable_skills[SkillType.CORE]
            if core_skills:
                # Use best matching core skill
                skill_plan.append(core_skills[0])
            else:
                # Fall back to execution skills
                execution_skills = applicable_skills[SkillType.EXECUTION]
                if execution_skills:
                    skill_plan.append(execution_skills[0])
        
        return skill_plan
    
    def _ground_skills_to_actions(
        self,
        skill_plan: List[Skill],
        problem: PlanningProblem,
        devices: List[AgentProfile]
    ) -> List[Dict[str, Any]]:
        """
        Ground skills to concrete actions.
        
        :param skill_plan: List of skills to execute
        :param problem: Planning problem
        :param devices: Available devices
        :return: List of grounded actions
        """
        grounded_actions = []
        
        for skill in skill_plan:
            # Get action sequence from skill
            for action_template in skill.action_sequence:
                # Ground action with problem context
                grounded_action = self._ground_action(action_template, skill, problem, devices)
                if grounded_action:
                    grounded_actions.append(grounded_action)
        
        return grounded_actions
    
    def _ground_action(
        self,
        action_template: Dict[str, Any],
        skill: Skill,
        problem: PlanningProblem,
        devices: List[AgentProfile]
    ) -> Optional[Dict[str, Any]]:
        """
        Ground a single action template to concrete action.
        
        :param action_template: Action template from skill
        :param skill: Skill this action belongs to
        :param problem: Planning problem
        :param devices: Available devices
        :return: Grounded action or None
        """
        # Copy template
        action = action_template.copy()
        
        # Assign device if not specified
        if "device" not in action.get("parameters", {}):
            # Use skill's application or first available device
            if skill.application:
                # Find device with matching application (UFO²)
                for device in devices:
                    if skill.application.lower() in device.device_id.lower():
                        action.setdefault("parameters", {})["device"] = device.device_id
                        break
            else:
                # Use first available device (UFO³)
                if devices:
                    action.setdefault("parameters", {})["device"] = devices[0].device_id
        
        # Add skill metadata
        action["skill_id"] = skill.skill_id
        action["skill_type"] = skill.skill_type.value
        action["source"] = "skill_augmented"
        
        return action

