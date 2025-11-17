# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
LLM-Based Domain Generator (NL2Plan-style)

Generates PDDL domain models dynamically from device capabilities and user requests.
Uses LLM to create domain definitions without manual engineering.
"""

import logging
import json
from typing import Dict, List, Optional, Any
from pathlib import Path

from galaxy.client.components.types import AgentProfile
from galaxy.planning.problem import PlanningProblem

logger = logging.getLogger(__name__)


class DomainGenerator:
    """
    Generates PDDL domains using LLM (NL2Plan approach).
    
    Dynamically creates domain models from:
    - Device capabilities
    - User requests
    - Common action templates
    """
    
    def __init__(
        self,
        llm_client=None,
        template_dir: Optional[Path] = None
    ):
        """
        Initialize domain generator.
        
        :param llm_client: LLM client for domain generation (optional, can be set later)
        :param template_dir: Directory containing action templates
        """
        self.llm_client = llm_client
        self.template_dir = template_dir or Path(__file__).parent / "templates"
        self.logger = logging.getLogger(__name__)
        
        # Load common action templates
        self.action_templates = self._load_templates()
    
    def _load_templates(self) -> Dict[str, Any]:
        """Load common action templates from YAML files"""
        templates = {}
        
        try:
            import yaml
            template_file = self.template_dir / "common_actions.yaml"
            if template_file.exists():
                with open(template_file, 'r') as f:
                    templates = yaml.safe_load(f) or {}
        except Exception as e:
            self.logger.warning(f"Could not load templates: {e}")
        
        return templates
    
    async def generate_domain(
        self,
        problem: PlanningProblem,
        devices: List[AgentProfile],
        use_llm: bool = True
    ) -> str:
        """
        Generate PDDL domain from problem and devices.
        
        :param problem: Planning problem
        :param devices: Available device profiles
        :param use_llm: Whether to use LLM for generation (fallback to templates if False)
        :return: PDDL domain string
        """
        if use_llm and self.llm_client:
            return await self._generate_with_llm(problem, devices)
        else:
            return self._generate_from_templates(problem, devices)
    
    async def _generate_with_llm(
        self,
        problem: PlanningProblem,
        devices: List[AgentProfile]
    ) -> str:
        """
        Generate domain using LLM (NL2Plan-style).
        
        :param problem: Planning problem
        :param devices: Available device profiles
        :return: PDDL domain string
        """
        # Build prompt for LLM
        prompt = self._build_domain_prompt(problem, devices)
        
        try:
            # Call LLM to generate domain
            response = await self.llm_client.query(prompt)
            
            # Extract PDDL domain from response
            domain = self._extract_pddl_domain(response)
            
            return domain
        except Exception as e:
            self.logger.error(f"LLM domain generation failed: {e}")
            # Fallback to template-based generation
            return self._generate_from_templates(problem, devices)
    
    def _generate_from_templates(
        self,
        problem: PlanningProblem,
        devices: List[AgentProfile]
    ) -> str:
        """
        Generate domain from templates (fallback method).
        
        :param problem: Planning problem
        :param devices: Available device profiles
        :return: PDDL domain string
        """
        # Collect all capabilities
        all_capabilities = set()
        for device in devices:
            all_capabilities.update(device.capabilities)
        
        # Build predicates
        predicates = [
            "(device-available ?d - device)",
            "(device-busy ?d - device)",
            "(capability-available ?d - device ?c - capability)",
            "(task-assigned ?t - task ?d - device)",
            "(task-completed ?t - task)",
            "(data-available ?data - data)",
            "(data-processed ?data - data)"
        ]
        
        # Build actions from templates and capabilities
        actions = []
        
        # Common actions
        actions.extend([
            self._action_assign_task(),
            self._action_execute_task(),
            self._action_complete_task(),
            self._action_transfer_data()
        ])
        
        # Capability-specific actions
        for capability in all_capabilities:
            if capability in self.action_templates:
                actions.append(self._action_from_template(capability))
        
        # Build domain
        domain = f"""(define (domain multi-device-orchestration)
    (:requirements :strips :typing)
    
    (:types
        device task capability data
    )
    
    (:predicates
        {' '.join(predicates)}
    )
    
    {chr(10).join(actions)}
)"""
        
        return domain
    
    def _build_domain_prompt(
        self,
        problem: PlanningProblem,
        devices: List[AgentProfile]
    ) -> str:
        """Build prompt for LLM domain generation"""
        device_info = "\n".join([
            f"- {d.device_id}: OS={d.os}, Capabilities={', '.join(d.capabilities)}"
            for d in devices
        ])
        
        return f"""Generate a PDDL domain for multi-device task orchestration.

User Request: {problem.metadata.get('user_request', '')}

Available Devices:
{device_info}

Required Capabilities: {', '.join(problem.goal.get('required_capabilities', []))}

Generate a complete PDDL domain definition with:
1. Types (device, task, capability, data)
2. Predicates for device states, task states, and data flow
3. Actions for:
   - Assigning tasks to devices
   - Executing tasks on devices
   - Transferring data between devices
   - Completing tasks

Return ONLY the PDDL domain code, no explanations."""
    
    def _extract_pddl_domain(self, llm_response: str) -> str:
        """Extract PDDL domain from LLM response"""
        # Try to find PDDL code block
        if "```" in llm_response:
            # Extract code between ```pddl and ```
            parts = llm_response.split("```")
            for i, part in enumerate(parts):
                if "pddl" in part.lower() or i > 0:
                    if i + 1 < len(parts):
                        return parts[i + 1].strip()
        
        # If no code block, assume entire response is PDDL
        return llm_response.strip()
    
    def _action_assign_task(self) -> str:
        """Generate assign_task action"""
        return """    (:action assign-task
        :parameters (?t - task ?d - device)
        :precondition (and
            (device-available ?d)
            (not (task-assigned ?t ?d))
        )
        :effect (and
            (task-assigned ?t ?d)
            (not (device-available ?d))
            (device-busy ?d)
        )
    )"""
    
    def _action_execute_task(self) -> str:
        """Generate execute_task action"""
        return """    (:action execute-task
        :parameters (?t - task ?d - device)
        :precondition (and
            (task-assigned ?t ?d)
            (device-busy ?d)
        )
        :effect (and
            (task-completed ?t)
        )
    )"""
    
    def _action_complete_task(self) -> str:
        """Generate complete_task action"""
        return """    (:action complete-task
        :parameters (?t - task ?d - device)
        :precondition (and
            (task-completed ?t)
            (task-assigned ?t ?d)
        )
        :effect (and
            (not (task-assigned ?t ?d))
            (not (device-busy ?d))
            (device-available ?d)
        )
    )"""
    
    def _action_transfer_data(self) -> str:
        """Generate transfer_data action"""
        return """    (:action transfer-data
        :parameters (?data - data ?from - device ?to - device)
        :precondition (and
            (data-available ?data)
            (device-available ?to)
        )
        :effect (and
            (data-available ?data)
        )
    )"""
    
    def _action_from_template(self, capability: str) -> str:
        """Generate action from template"""
        template = self.action_templates.get(capability, {})
        
        action_name = template.get("name", f"execute-{capability}")
        params = template.get("parameters", "?d - device")
        preconditions = template.get("preconditions", "(device-available ?d)")
        effects = template.get("effects", "(task-completed)")
        
        return f"""    (:action {action_name}
        :parameters ({params})
        :precondition (and {preconditions})
        :effect (and {effects})
    )"""

