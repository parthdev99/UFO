"""
Application Planning Problem for UFO²

Formulates planning problems for multi-application workflows.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

from galaxy.planning.problem import PlanningProblem

logger = logging.getLogger(__name__)


@dataclass
class ApplicationPlanningProblem(PlanningProblem):
    """
    Planning problem for application-based workflows.
    Extends PlanningProblem with application-specific logic.
    """
    
    @classmethod
    def from_request(
        cls,
        user_request: str,
        applications: List[Dict[str, Any]],
        completed_subtasks: Optional[List[str]] = None
    ) -> "ApplicationPlanningProblem":
        """
        Create planning problem from user request and available applications.
        
        :param user_request: Natural language request
        :param applications: List of available applications
        :param completed_subtasks: Previously completed subtasks
        :return: ApplicationPlanningProblem instance
        """
        # Build initial state from applications
        initial_state = {
            "applications_available": [app.get("name") for app in applications],
            "applications_open": [],  # Track which apps are currently open
            "capabilities": {}
        }
        
        # Map capabilities by application
        for app in applications:
            app_name = app.get("name", "unknown")
            initial_state["capabilities"][app_name] = app.get("capabilities", [])
        
        # Add completed subtasks to initial state
        if completed_subtasks:
            initial_state["completed_subtasks"] = completed_subtasks
        
        # Extract goal from request
        goal = {
            "description": user_request,
            "required_capabilities": cls._extract_required_capabilities(user_request),
            "applications_needed": cls._estimate_applications_needed(user_request, applications)
        }
        
        # Create objects dictionary
        objects = {
            "application": [app.get("name") for app in applications],
            "capability": list(set(
                cap for app in applications for cap in app.get("capabilities", [])
            ))
        }
        
        return cls(
            problem_name=f"app_problem_{user_request[:50].replace(' ', '_')}",
            initial_state=initial_state,
            goal=goal,
            objects=objects,
            metadata={
                "user_request": user_request,
                "applications": applications
            }
        )
    
    @staticmethod
    def _extract_required_capabilities(request: str) -> List[str]:
        """Extract required capabilities from request"""
        # Reuse parent class method
        return PlanningProblem._extract_required_capabilities(request)
    
    @staticmethod
    def _estimate_applications_needed(
        request: str,
        applications: List[Dict[str, Any]]
    ) -> List[str]:
        """Estimate which applications are needed"""
        required_caps = ApplicationPlanningProblem._extract_required_capabilities(request)
        needed_apps = []
        
        for app in applications:
            app_caps = app.get("capabilities", [])
            if any(cap in app_caps for cap in required_caps):
                needed_apps.append(app.get("name"))
        
        return needed_apps

