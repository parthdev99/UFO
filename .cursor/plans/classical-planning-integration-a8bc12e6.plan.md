<!-- a8bc12e6-446c-4824-9b66-c79b6f52ed9a cff3e236-80ca-42df-8345-dac8c5f89124 -->
# GUI Agent Reasoning & Planning Enhancement Plan

## Current State Analysis

### What's Already Implemented

**UFO²:**

- ✅ Speculative multi-action execution (51% LLM call reduction)
- ✅ Knowledge substrate (RAG: docs, Bing, experience, demonstrations)
- ✅ Memory system (short-term Memory + long-term Blackboard)
- ✅ Hybrid GUI+API action selection
- ✅ Basic plan/subtask structure in HostAgent
- ✅ Experience learning from successful executions

**UFO³ Galaxy:**

- ✅ Classical planning integration (unified-planning)
- ✅ Graph-based planning (UTG-style MultiDeviceStateGraph)
- ✅ Domain generation (LLM-based PDDL)
- ✅ Domain learning (PSALM-style from execution feedback)
- ✅ TaskConstellation DAG structure

### Research Findings: Best Practices

1. **Hierarchical Multimodal Skills (HMS)** - Mirage-1: Abstract trajectories into execution/core/meta skills with SA-MCTS
2. **PAL-UI**: Active look-back with adaptive retrieval of past observations during planning
3. **Log2Plan**: Task mining from user behavior logs + two-level planning structure
4. **Co-EPG**: Iterative feedback loop between planning and grounding models
5. **Orcust**: Principle-constrained reward modeling + online trajectory construction
6. **Agent+P**: UI Transition Graph (UTG) - partially implemented

## Implementation Plan

### Phase 1: Enhanced State Graph & Pathfinding (High Priority)

**Files to modify:**

- `galaxy/planning/state_graph.py` - Enhance UTG implementation
- `ufo/planning/application_graph.py` - Add application-specific UTG
- `galaxy/planning/graph_planner.py` - Add advanced pathfinding

**Changes:**

1. **Enhanced UTG Construction:**

- Add UI element nodes (buttons, forms, dialogs) as graph nodes
- Model application screens as states (not just device states)
- Add transition probabilities based on execution history
- Support weighted edges for cost-based pathfinding

2. **Advanced Pathfinding:**

- Implement A* with heuristic based on goal similarity
- Add Dijkstra for shortest path when costs are known
- Support multi-goal pathfinding (handle multiple objectives)

3. **Application-Specific UTG:**

- Build UTG from AppPuppeteer's UITree
- Model screen transitions (e.g., Excel: Home → Insert → Charts)
- Track UI element visibility and accessibility

### Phase 2: Hierarchical Skill Abstraction (High Priority)

**New files:**

- `galaxy/planning/skills/__init__.py`
- `galaxy/planning/skills/skill_library.py` - Skill storage and retrieval
- `galaxy/planning/skills/skill_abstraction.py` - Extract skills from trajectories
- `galaxy/planning/skills/skill_planner.py` - Plan using skill hierarchy

**Implementation:**

1. **Skill Hierarchy:**

- **Execution Skills**: Low-level actions (click, type, select)
- **Core Skills**: Task-level patterns (fill_form, create_chart, send_email)
- **Meta Skills**: Workflow patterns (data_pipeline, report_generation)

2. **Skill Extraction:**

- Mine skills from successful execution traces in Memory/Blackboard
- Extract from experience learning database
- Build skill library with preconditions, effects, and success rates

3. **Skill-Augmented Planning:**

- Use skills to reduce action search space
- Plan at skill level first, then ground to actions
- Reuse successful skill sequences

### Phase 3: Active Memory Retrieval (PAL-UI Style) (Medium Priority)

**New files:**

- `galaxy/planning/memory_retrieval.py` - Adaptive retrieval system
- `ufo/planning/host_memory_retrieval.py` - UFO² integration

**Modify:**

- `galaxy/agents/planning_strategy.py` - Add memory retrieval before planning
- `ufo/agents/processors/strategies/host_agent_processing_strategy.py` - Integrate retrieval

**Implementation:**

1. **Dual-Level Summarization:**

- High-level: Summarize entire execution trajectory
- Low-level: Extract specific screenshots/observations for key decision points

2. **Adaptive Retrieval:**

- During planning, identify when past observations are needed
- Retrieve relevant screenshots from Memory based on current task similarity
- Use semantic search to find similar past states

3. **Integration:**

- Add retrieved observations to planning context
- Use for grounding predictions in historical patterns

### Phase 4: Task Mining & Pattern Extraction (Medium Priority)

**New files:**

- `galaxy/planning/task_mining.py` - Extract patterns from logs
- `ufo/planning/application_patterns.py` - Application-specific patterns

**Modify:**

- `galaxy/planning/domain_learner.py` - Integrate task mining
- `ufo/agents/memory/memory.py` - Add pattern extraction hooks

**Implementation:**

1. **Log Analysis:**

- Parse execution traces from Memory/Blackboard
- Extract common action sequences
- Identify user-specific patterns

2. **Pattern Dictionary:**

- Build task dictionary mapping user commands to action sequences
- Store patterns with success rates and contexts
- Support pattern composition (combine simple patterns)

3. **Two-Level Planning:**

- High-level: Map user request to task dictionary patterns
- Low-level: Ground patterns to real-time GUI context

### Phase 5: Co-Evolution Planning & Grounding (Low Priority)

**New files:**

- `galaxy/planning/co_evolution.py` - Iterative planning/grounding loop

**Implementation:**

1. **Planning Model:**

- Generate diverse strategies for task completion
- Explore alternative approaches

2. **Grounding Model:**

- Validate plans against current UI state
- Provide rewards based on feasibility

3. **Iterative Loop:**

- Planning model generates candidates
- Grounding model evaluates and provides feedback
- Planning model refines based on rewards
- Repeat until convergence

### Phase 6: Enhanced Domain Learning (Medium Priority)

**Modify:**

- `galaxy/planning/domain_learner.py` - Enhance with reward modeling

**Implementation:**

1. **Principle-Constrained Reward Modeling:**

- Define interpretable reward signals (task completion, efficiency, accuracy)
- Learn action models with reward-based feedback
- Track success/failure patterns

2. **Online Trajectory Construction:**

- Collect structured GUI interaction trajectories
- Build domain models from real execution data
- Update preconditions/effects based on observed outcomes

### Phase 7: Integration & Optimization

**Modify:**

- `galaxy/agents/planning_strategy.py` - Integrate all components
- `ufo/planning/host_planning_strategy.py` - Integrate for UFO²
- `config/galaxy/planning.yaml` - Add new configuration options
- `config/ufo/planning.yaml` - Add UFO² planning config

**Integration Points:**

1. **Planning Pipeline:**

- Memory retrieval → Skill selection → Graph pathfinding → Classical planning → Grounding validation

2. **Fallback Strategy:**

- Try planning with skills → Fallback to graph planning → Fallback to classical → Fallback to LLM

3. **Configuration:**

- Enable/disable each component independently
- Set skill library paths
- Configure memory retrieval parameters

## Priority Order

1. **Phase 1** (Enhanced State Graph) - Foundation for all other improvements
2. **Phase 2** (Hierarchical Skills) - Major efficiency gain, reduces search space
3. **Phase 3** (Memory Retrieval) - Improves planning quality with context
4. **Phase 4** (Task Mining) - Learns from user patterns
5. **Phase 6** (Enhanced Domain Learning) - Improves existing component
6. **Phase 5** (Co-Evolution) - Advanced optimization, can be added later
7. **Phase 7** (Integration) - Throughout all phases

## Expected Benefits (UFO² + UFO³)

**Shared Benefits:**

- **Reduced LLM Calls**: Skill-based planning + memory retrieval = fewer planning queries
- **Better Success Rate**: Hierarchical skills + task mining = more reliable execution
- **Faster Execution**: Graph pathfinding + skill reuse = optimal action sequences
- **Adaptability**: Task mining + domain learning = learns from user behavior
- **Human-like Reasoning**: Active memory + skill abstraction = contextual decision-making

**UFO²-Specific:**

- Better multi-application workflow planning
- Application-specific skill reuse (Excel, Word, Outlook patterns)
- Improved HostAgent plan quality

**UFO³-Specific:**

- Better multi-device task orchestration
- Device capability-aware planning
- Optimized TaskConstellation generation

## Testing Strategy

1. **Unit Tests**: Each component independently
2. **Integration Tests**: Full planning pipeline
3. **Benchmark Tests**: Compare against baseline (current LLM-only approach)
4. **Real-world Tasks**: Test on Windows Agent Arena and OSWorld benchmarks

### To-dos

- [ ] Enhance MultiDeviceStateGraph with UI element nodes, screen states, transition probabilities, and weighted edges for cost-based pathfinding
- [ ] Implement A* and Dijkstra pathfinding algorithms in GraphPlanner with goal similarity heuristics
- [ ] Build application-specific UTG from AppPuppeteer UITree in ufo/planning/application_graph.py
- [ ] Create skill library system with execution/core/meta skill hierarchy in galaxy/planning/skills/
- [ ] Implement skill extraction from execution traces in Memory/Blackboard and experience database
- [ ] Create skill-augmented planner that plans at skill level first, then grounds to actions
- [ ] Implement PAL-UI style active memory retrieval with dual-level summarization in galaxy/planning/memory_retrieval.py
- [ ] Integrate memory retrieval into planning strategies (galaxy and ufo) to retrieve relevant past observations during planning
- [ ] Implement task mining system to extract patterns from execution logs and build task dictionary in galaxy/planning/task_mining.py
- [ ] Implement two-level planning: high-level pattern mapping + low-level GUI grounding
- [ ] Enhance DomainLearner with principle-constrained reward modeling and online trajectory construction
- [ ] Integrate all components into planning pipeline with proper fallback strategy and configuration