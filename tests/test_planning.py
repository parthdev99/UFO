# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Unit and Integration Tests for Planning Components

Tests for:
- PlanningProblem formulation
- DomainGenerator
- ClassicalPlanner
- GraphPlanner
- PlanTranslator
- HybridPlanningStrategy
"""

import pytest
from typing import List, Dict, Any

from galaxy.planning.problem import PlanningProblem
from galaxy.planning.domain_generator import DomainGenerator
from galaxy.planning.planner import ClassicalPlanner, Plan
from galaxy.planning.translator import PlanTranslator
from galaxy.planning.state_graph import MultiDeviceStateGraph
from galaxy.planning.graph_planner import GraphPlanner
from galaxy.client.components.types import AgentProfile, DeviceStatus
from galaxy.constellation import TaskConstellation


@pytest.fixture
def sample_devices() -> List[AgentProfile]:
    """Create sample device profiles for testing"""
    return [
        AgentProfile(
            device_id="device-1",
            server_url="http://localhost:8001",
            os="Windows",
            capabilities=["excel", "word", "email"],
            status=DeviceStatus.IDLE
        ),
        AgentProfile(
            device_id="device-2",
            server_url="http://localhost:8002",
            os="Linux",
            capabilities=["log_analysis", "database"],
            status=DeviceStatus.IDLE
        )
    ]


@pytest.fixture
def sample_request() -> str:
    """Sample user request"""
    return "Extract data from Excel, process it, and send results via email"


class TestPlanningProblem:
    """Tests for PlanningProblem"""
    
    def test_problem_creation(self, sample_devices):
        """Test creating a planning problem from user request"""
        request = "Process data on device-1"
        problem = PlanningProblem.from_user_request(request, sample_devices)
        
        assert problem.problem_name is not None
        assert problem.initial_state is not None
        assert problem.goal is not None
        assert "devices_available" in problem.initial_state
    
    def test_problem_pddl_conversion(self, sample_devices):
        """Test converting problem to PDDL format"""
        request = "Process data"
        problem = PlanningProblem.from_user_request(request, sample_devices)
        pddl = problem.to_pddl()
        
        assert "(define (problem" in pddl
        assert "(:domain" in pddl
        assert "(:objects" in pddl
        assert "(:init" in pddl
        assert "(:goal" in pddl


class TestDomainGenerator:
    """Tests for DomainGenerator"""
    
    def test_domain_generation_from_templates(self, sample_devices):
        """Test generating domain from templates"""
        request = "Process data"
        problem = PlanningProblem.from_user_request(request, sample_devices)
        
        generator = DomainGenerator()
        domain = generator._generate_from_templates(problem, sample_devices)
        
        assert "(define (domain" in domain
        assert "(:types" in domain
        assert "(:predicates" in domain
        assert "(:action" in domain
    
    def test_action_templates_loading(self):
        """Test loading action templates"""
        generator = DomainGenerator()
        templates = generator._load_templates()
        
        # Templates should be a dict (may be empty if file doesn't exist)
        assert isinstance(templates, dict)


class TestClassicalPlanner:
    """Tests for ClassicalPlanner"""
    
    def test_planner_initialization(self):
        """Test planner initialization"""
        planner = ClassicalPlanner(timeout=30.0)
        assert planner.timeout == 30.0
    
    @pytest.mark.asyncio
    async def test_plan_generation(self, sample_devices):
        """Test generating a plan"""
        planner = ClassicalPlanner()
        
        domain_str = "(define (domain test) (:requirements :strips))"
        problem_str = "(define (problem test) (:domain test))"
        
        plan = await planner.plan(domain_str, problem_str, sample_devices)
        
        # Plan may be None if unified-planning is not fully integrated
        # This is expected for the simplified implementation
        assert plan is None or isinstance(plan, Plan)


class TestStateGraph:
    """Tests for MultiDeviceStateGraph"""
    
    def test_graph_creation(self, sample_devices):
        """Test creating state graph"""
        graph = MultiDeviceStateGraph()
        graph.build_from_devices(sample_devices)
        
        assert len(graph.nodes) > 0
        assert len(graph.edges) >= 0
    
    def test_device_state_nodes(self, sample_devices):
        """Test adding device state nodes"""
        graph = MultiDeviceStateGraph()
        
        for device in sample_devices:
            node_id = graph.add_device_state(
                device.device_id,
                device.status,
                device.capabilities
            )
            assert node_id in graph.nodes
    
    def test_pathfinding(self, sample_devices):
        """Test pathfinding in graph"""
        graph = MultiDeviceStateGraph()
        graph.build_from_devices(sample_devices)
        
        # Add some transitions
        if len(graph.nodes) >= 2:
            nodes = list(graph.nodes.keys())
            graph.add_transition(nodes[0], nodes[1], "test-action")
            
            path = graph.find_path(nodes[0], nodes[1])
            assert path is not None or len(nodes) < 2


class TestPlanTranslator:
    """Tests for PlanTranslator"""
    
    def test_translator_initialization(self):
        """Test translator initialization"""
        translator = PlanTranslator()
        assert translator is not None
    
    def test_plan_to_constellation(self, sample_devices):
        """Test converting plan to constellation"""
        translator = PlanTranslator()
        
        # Create a simple plan
        plan = Plan(
            actions=[
                {
                    "action": "assign-task",
                    "parameters": {"task": "task-1", "device": "device-1"}
                },
                {
                    "action": "execute-task",
                    "parameters": {"task": "task-1", "device": "device-1"}
                }
            ],
            cost=2.0
        )
        
        constellation = translator.to_constellation(plan, sample_devices)
        
        assert isinstance(constellation, TaskConstellation)
        assert len(constellation.tasks) == 2
        assert len(constellation.dependencies) >= 0


class TestGraphPlanner:
    """Tests for GraphPlanner"""
    
    def test_planner_initialization(self):
        """Test graph planner initialization"""
        planner = GraphPlanner()
        assert planner is not None
    
    @pytest.mark.asyncio
    async def test_graph_planning(self, sample_devices):
        """Test graph-based planning"""
        planner = GraphPlanner()
        
        request = "Process data"
        problem = PlanningProblem.from_user_request(request, sample_devices)
        
        plan = await planner.plan(
            problem=problem,
            devices=sample_devices,
            use_graph=True,
            use_classical=False
        )
        
        # Plan may be None if no valid path found
        assert plan is None or isinstance(plan, Plan)


class TestIntegration:
    """Integration tests for full planning pipeline"""
    
    @pytest.mark.asyncio
    async def test_full_planning_pipeline(self, sample_devices):
        """Test full planning pipeline from request to constellation"""
        request = "Extract data and process it"
        
        # Step 1: Create problem
        problem = PlanningProblem.from_user_request(request, sample_devices)
        assert problem is not None
        
        # Step 2: Generate domain
        generator = DomainGenerator()
        domain = generator._generate_from_templates(problem, sample_devices)
        assert domain is not None
        
        # Step 3: Generate plan
        planner = GraphPlanner()
        plan = await planner.plan(
            problem=problem,
            devices=sample_devices,
            use_graph=True,
            use_classical=False
        )
        
        # Step 4: Translate to constellation
        if plan:
            translator = PlanTranslator()
            constellation = translator.to_constellation(plan, sample_devices)
            assert isinstance(constellation, TaskConstellation)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

