"""
Skill Abstraction

Extracts skills from execution traces in Memory/Blackboard and experience database.
Implements hierarchical skill mining (HMS approach).
"""

import logging
from typing import Dict, List, Optional, Any, Set
from datetime import datetime

from galaxy.planning.skills.skill_types import Skill, SkillType
from galaxy.planning.skills.skill_library import SkillLibrary

logger = logging.getLogger(__name__)


class SkillAbstraction:
    """
    Extracts hierarchical skills from execution traces.
    
    Workflow:
    1. Extract execution skills from low-level action sequences
    2. Identify core skills from successful task completions
    3. Compose meta skills from core skill sequences
    """
    
    def __init__(self, skill_library: Optional[SkillLibrary] = None):
        """
        Initialize skill abstraction.
        
        :param skill_library: Skill library to store extracted skills
        """
        self.skill_library = skill_library or SkillLibrary()
        self.logger = logging.getLogger(__name__)
    
    def extract_from_traces(
        self,
        execution_traces: List[Dict[str, Any]],
        application: Optional[str] = None,
        device_capabilities: Optional[List[str]] = None
    ) -> List[Skill]:
        """
        Extract skills from execution traces.
        
        :param execution_traces: List of execution trace dictionaries
        :param application: Application name (UFO²)
        :param device_capabilities: Device capabilities (UFO³)
        :return: List of extracted skills
        """
        extracted_skills = []
        
        # Group traces by outcome
        successful_traces = [t for t in execution_traces if t.get("success", False)]
        failed_traces = [t for t in execution_traces if not t.get("success", False)]
        
        # Extract execution skills from action sequences
        execution_skills = self._extract_execution_skills(successful_traces, application, device_capabilities)
        extracted_skills.extend(execution_skills)
        
        # Extract core skills from successful task completions
        core_skills = self._extract_core_skills(successful_traces, application, device_capabilities)
        extracted_skills.extend(core_skills)
        
        # Extract meta skills from workflow patterns
        meta_skills = self._extract_meta_skills(successful_traces, application, device_capabilities)
        extracted_skills.extend(meta_skills)
        
        # Add to library
        for skill in extracted_skills:
            self.skill_library.add_skill(skill)
        
        self.logger.info(f"Extracted {len(extracted_skills)} skills from {len(execution_traces)} traces")
        return extracted_skills
    
    def _extract_execution_skills(
        self,
        traces: List[Dict[str, Any]],
        application: Optional[str],
        device_capabilities: Optional[List[str]]
    ) -> List[Skill]:
        """Extract low-level execution skills"""
        skills = []
        
        # Group similar action sequences
        action_patterns: Dict[str, List[Dict[str, Any]]] = {}
        
        for trace in traces:
            actions = trace.get("actions", [])
            if not actions:
                continue
            
            # Create pattern key from action sequence
            pattern_key = self._create_pattern_key(actions)
            
            if pattern_key not in action_patterns:
                action_patterns[pattern_key] = []
            action_patterns[pattern_key].append(trace)
        
        # Create skills from frequent patterns
        for pattern_key, pattern_traces in action_patterns.items():
            if len(pattern_traces) >= 2:  # At least 2 occurrences
                # Use first trace as template
                template_trace = pattern_traces[0]
                actions = template_trace.get("actions", [])
                
                if len(actions) <= 3:  # Execution skills are short sequences
                    skill = Skill(
                        skill_id=f"exec_{len(skills)}",
                        skill_type=SkillType.EXECUTION,
                        name=f"Execute: {actions[0].get('action', 'unknown')}",
                        description=f"Execute action sequence: {pattern_key}",
                        action_sequence=actions,
                        application=application,
                        device_capabilities=device_capabilities or [],
                        success_count=len([t for t in pattern_traces if t.get("success")]),
                        failure_count=len([t for t in pattern_traces if not t.get("success")]),
                        examples=pattern_traces[:5]  # Keep first 5 examples
                    )
                    skills.append(skill)
        
        return skills
    
    def _extract_core_skills(
        self,
        traces: List[Dict[str, Any]],
        application: Optional[str],
        device_capabilities: Optional[List[str]]
    ) -> List[Skill]:
        """Extract task-level core skills"""
        skills = []
        
        # Group traces by task type/description
        task_patterns: Dict[str, List[Dict[str, Any]]] = {}
        
        for trace in traces:
            task_description = trace.get("task_description") or trace.get("goal", "unknown")
            task_key = self._normalize_task_key(task_description)
            
            if task_key not in task_patterns:
                task_patterns[task_key] = []
            task_patterns[task_key].append(trace)
        
        # Create core skills from task patterns
        for task_key, task_traces in task_patterns.items():
            if len(task_traces) >= 2:  # At least 2 occurrences
                # Use most successful trace as template
                template_trace = max(task_traces, key=lambda t: 1.0 if t.get("success") else 0.0)
                actions = template_trace.get("actions", [])
                
                # Extract preconditions and effects
                preconditions = self._extract_preconditions(template_trace)
                effects = self._extract_effects(template_trace)
                
                skill = Skill(
                    skill_id=f"core_{len(skills)}",
                    skill_type=SkillType.CORE,
                    name=f"Task: {task_key}",
                    description=f"Complete task: {task_key}",
                    action_sequence=actions,
                    preconditions=preconditions,
                    effects=effects,
                    application=application,
                    device_capabilities=device_capabilities or [],
                    success_count=len([t for t in task_traces if t.get("success")]),
                    failure_count=len([t for t in task_traces if not t.get("success")]),
                    examples=task_traces[:5]
                )
                skills.append(skill)
        
        return skills
    
    def _extract_meta_skills(
        self,
        traces: List[Dict[str, Any]],
        application: Optional[str],
        device_capabilities: Optional[List[str]]
    ) -> List[Skill]:
        """Extract workflow-level meta skills"""
        skills = []
        
        # Identify workflow patterns (sequences of tasks)
        workflow_patterns: Dict[str, List[Dict[str, Any]]] = {}
        
        for trace in traces:
            # Extract workflow signature from task sequence
            workflow_key = self._extract_workflow_key(trace)
            
            if workflow_key not in workflow_patterns:
                workflow_patterns[workflow_key] = []
            workflow_patterns[workflow_key].append(trace)
        
        # Create meta skills from workflow patterns
        for workflow_key, workflow_traces in workflow_patterns.items():
            if len(workflow_traces) >= 2:  # At least 2 occurrences
                template_trace = max(workflow_traces, key=lambda t: 1.0 if t.get("success") else 0.0)
                
                # Find component core skills
                component_skill_ids = self._identify_component_skills(template_trace)
                
                skill = Skill(
                    skill_id=f"meta_{len(skills)}",
                    skill_type=SkillType.META,
                    name=f"Workflow: {workflow_key}",
                    description=f"Execute workflow: {workflow_key}",
                    action_sequence=template_trace.get("actions", []),
                    preconditions=self._extract_preconditions(template_trace),
                    effects=self._extract_effects(template_trace),
                    application=application,
                    device_capabilities=device_capabilities or [],
                    composed_of=component_skill_ids,
                    success_count=len([t for t in workflow_traces if t.get("success")]),
                    failure_count=len([t for t in workflow_traces if not t.get("success")]),
                    examples=workflow_traces[:3]
                )
                skills.append(skill)
        
        return skills
    
    def _create_pattern_key(self, actions: List[Dict[str, Any]]) -> str:
        """Create pattern key from action sequence"""
        action_types = [a.get("action", "unknown") for a in actions]
        return "->".join(action_types)
    
    def _normalize_task_key(self, task_description: str) -> str:
        """Normalize task description to key"""
        # Simple normalization: lowercase, remove special chars
        return task_description.lower().strip()[:50]
    
    def _extract_workflow_key(self, trace: Dict[str, Any]) -> str:
        """Extract workflow signature from trace"""
        tasks = trace.get("tasks", [])
        if tasks:
            task_names = [t.get("name", "task") for t in tasks]
            return "->".join(task_names)
        return "workflow_unknown"
    
    def _extract_preconditions(self, trace: Dict[str, Any]) -> Set[str]:
        """Extract preconditions from trace initial state"""
        preconditions = set()
        initial_state = trace.get("initial_state", {})
        
        # Extract state predicates
        for key, value in initial_state.items():
            if isinstance(value, bool) and value:
                preconditions.add(f"({key})")
            elif isinstance(value, list) and value:
                preconditions.add(f"({key} {' '.join(str(v) for v in value)})")
        
        return preconditions
    
    def _extract_effects(self, trace: Dict[str, Any]) -> Set[str]:
        """Extract effects from trace state changes"""
        effects = set()
        initial_state = trace.get("initial_state", {})
        final_state = trace.get("final_state", {})
        
        # Compare states to identify changes
        for key in final_state:
            if key not in initial_state or initial_state[key] != final_state[key]:
                effects.add(f"({key} {' '.join(str(v) for v in (final_state[key] if isinstance(final_state[key], list) else [final_state[key]]))})")
        
        return effects
    
    def _identify_component_skills(self, trace: Dict[str, Any]) -> List[str]:
        """Identify component core/execution skills from trace"""
        component_ids = []
        
        # Try to match trace actions to existing core skills
        actions = trace.get("actions", [])
        for skill_id, skill in self.skill_library.skills.items():
            if skill.skill_type in [SkillType.CORE, SkillType.EXECUTION]:
                # Check if skill's action sequence matches part of trace
                if self._sequence_matches(actions, skill.action_sequence):
                    component_ids.append(skill_id)
        
        return component_ids
    
    def _sequence_matches(self, sequence: List[Dict], pattern: List[Dict]) -> bool:
        """Check if pattern matches part of sequence"""
        if len(pattern) > len(sequence):
            return False
        
        for i in range(len(sequence) - len(pattern) + 1):
            if all(
                sequence[i + j].get("action") == pattern[j].get("action")
                for j in range(len(pattern))
            ):
                return True
        
        return False

