"""
Day 2: Conditional Routing & Code Quality
DevAgent - Building a Lovable Clone

A self-correcting React component generator that demonstrates:
- Quality evaluation of generated code
- Conditional routing based on quality score
- Iterative refinement (loop-back pattern)
- Maximum iterations safety
- Feedback-driven improvements

New concepts:
- Conditional edges
- Routing functions
- Loop patterns with exit conditions
- Quality thresholds
- State accumulation for feedback
"""

from typing import Annotated, List, Literal
import operator
import sys
import re
from pathlib import Path
from datetime import datetime

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field

# Add src directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from shared.config import settings
from shared.models import get_llm, print_model_info


# ============================================
# HELPER FUNCTIONS
# ============================================

def clean_component_name(name: str) -> str:
    """Clean component name to ensure valid filename."""
    name = name.replace('**', '').replace('*', '').replace('`', '')
    name = name.replace('"', '').replace("'", '').strip()
    name = re.sub(r'[^a-zA-Z0-9]', '', name)
    if name and name[0].islower():
        name = name[0].upper() + name[1:]
    return name or "CustomComponent"


# ============================================
# STATE DEFINITION
# ============================================

class CodeGenState(BaseModel):
    """Enhanced state with quality tracking and iteration management."""

    user_request: str = Field(description="User's component description")
    messages: Annotated[List, operator.add] = Field(default_factory=list)

    # Component spec
    component_name: str = Field(default="")
    component_type: str = Field(default="")
    features: List[str] = Field(default_factory=list)
    styling: str = Field(default="css")

    # Generated code
    component_code: str = Field(default="")
    css_code: str = Field(default="")

    # NEW: Quality tracking
    quality_score: float = Field(default=0.0, description="Quality 0-1")
    quality_issues: Annotated[List[str], operator.add] = Field(
        default_factory=list,
        description="Accumulated issues across iterations"
    )
    test_code: str = Field(default="", description="Generated test code")

    # NEW: Iteration tracking
    iteration: int = Field(default=0, description="Current iteration")
    max_iterations: int = Field(default=3, description="Max loops")

    # Output
    output_dir: str = Field(default="./generated")
    files_created: List[str] = Field(default_factory=list)
    step_count: int = Field(default=0)
    status: str = Field(default="started")

    class Config:
        arbitrary_types_allowed = True


# ============================================
# INITIALIZE LLM
# ============================================

llm = get_llm()


# ============================================
# NODE DEFINITIONS
# ============================================

def analyze_request(state: dict) -> dict:
    """Node 1: Analyze User Request (unchanged from Day 1)"""
    print(f"\n{'='*60}")
    print("🎯 STEP 1: ANALYZING REQUEST")
    print(f"{'='*60}")
    print(f"Request: {state['user_request']}")

    prompt = f"""Analyze this component request: "{state['user_request']}"

Extract (plain text, no markdown):
Component Name: [PascalCase]
Type: functional
Features:
- [feature 1]
- [feature 2]
Styling: css"""

    response = llm.invoke([HumanMessage(content=prompt)])
    analysis = response.content

    # Parse
    lines = analysis.split('\n')
    component_name = "CustomComponent"
    features = []

    for line in lines:
        line = line.strip()
        if "Component Name:" in line or "component name:" in line.lower():
            parts = line.split(":", 1)
            if len(parts) > 1:
                component_name = clean_component_name(parts[1])
        elif line.startswith("-"):
            features.append(line[1:].strip())

    print(f"\n📋 Component: {component_name}")
    print(f"   Features: {len(features)}")

    return {
        **state,
        "component_name": component_name,
        "component_type": "functional",
        "features": features,
        "styling": "css",
        "step_count": state.get("step_count", 0) + 1
    }


def generate_component(state: dict) -> dict:
    """
    Node 2: Generate React Component Code

    NEW: Uses feedback from previous iterations if available!
    """
    current_iteration = state.get("iteration", 0) + 1

    print(f"\n{'='*60}")
    print(f"⚡ STEP 2: GENERATING COMPONENT (Iteration {current_iteration})")
    print(f"{'='*60}")

    features_list = "\n".join(f"- {f}" for f in state.get('features', []))

    # Build prompt with feedback from previous attempts
    if current_iteration == 1:
        feedback_section = ""
    else:
        previous_issues = state.get('quality_issues', [])
        if previous_issues:
            issues_text = "\n".join(f"- {issue}" for issue in previous_issues[-3:])
            feedback_section = f"""
IMPORTANT: Previous attempt had these issues:
{issues_text}

Make sure to fix these in this version!
"""
        else:
            feedback_section = "\nIMPORTANT: Improve quality and completeness!\n"

    prompt = f"""Generate a React functional component.

Component Name: {state['component_name']}
Features:
{features_list}

{feedback_section}

Requirements:
- Import React (and hooks if needed)
- Clean JSX structure
- Props with clear purpose
- Export statement
- Testable design (data-testid attributes)
- No console.logs
- Production-ready

Output only code, no explanations."""

    print(f"🤔 Generating code (attempt {current_iteration})...")

    response = llm.invoke([HumanMessage(content=prompt)])
    code = response.content

    # Clean markdown fences
    if "```" in code:
        parts = code.split("```")
        for part in parts:
            if "import" in part or "export" in part:
                code = part.strip()
                lines = code.split('\n')
                if lines and lines[0].strip() in ['javascript', 'jsx', 'react', 'js']:
                    code = '\n'.join(lines[1:])
                break

    print(f"✅ Generated {len(code)} characters")

    return {
        **state,
        "component_code": code,
        "iteration": current_iteration,
        "step_count": state.get("step_count", 0) + 1
    }


def generate_styles(state: dict) -> dict:
    """Node 3: Generate CSS (same as Day 1)"""
    print(f"\n{'='*60}")
    print("🎨 STEP 3: GENERATING STYLES")
    print(f"{'='*60}")

    component_name = state['component_name']
    css_class = re.sub(r'([A-Z])', r'-\1', component_name).lower().lstrip('-')

    prompt = f"""Generate modern CSS for {component_name}.

Use class: .{css_class}

Include: responsive design, modern styles, hover effects.
Output only CSS, no explanations."""

    response = llm.invoke([HumanMessage(content=prompt)])
    css = response.content

    if "```" in css:
        parts = css.split("```")
        for part in parts:
            if "{" in part:
                css = part.strip()
                lines = css.split('\n')
                if lines and lines[0].strip() == 'css':
                    css = '\n'.join(lines[1:])
                break

    print(f"✅ Generated CSS")

    return {
        **state,
        "css_code": css,
        "step_count": state.get("step_count", 0) + 1
    }


def generate_tests(state: dict) -> dict:
    """
    Node 4: Generate Test Cases (NEW!)

    Creates Jest + React Testing Library tests for the component.
    """
    print(f"\n{'=' * 60}")
    print("🧪 STEP 4: GENERATING TESTS")
    print(f"{'=' * 60}")

    component_name = state['component_name']
    component_code = state['component_code']
    features = state.get('features', [])

    features_list = "\n".join(f"- {f}" for f in features)

    # Extract props from component code (simple heuristic)
    has_props = "props" in component_code.lower() or "Props" in component_code

    prompt = f"""Generate comprehensive Jest tests for this React component.

    Component: {component_name}
    Features to test:
    {features_list}

    Component code preview:
    {component_code[:300]}...

    Create tests using Jest and React Testing Library with:
    1. Import statements (including @testing-library/react)
    2. Test suite for {component_name}
    3. Tests for:
       - Component renders without crashing
       - Key features work correctly
       - Props are handled properly (if applicable)
       - User interactions (if applicable)
    4. Use data-testid for queries
    5. Clear test descriptions

    Output only the test code, no explanations.
    Use this format:

    import React from 'react';
    import {{ render, screen }} from '@testing-library/react';
    import {component_name} from './{component_name}';

    describe('{component_name}', () => {{
      test('renders without crashing', () => {{
        // test code
      }});

      // more tests...
    }});
    """

    print(f"🤔 Generating tests for {component_name}...")

    response = llm.invoke([HumanMessage(content=prompt)])
    test_code = response.content

    # Clean markdown fences
    if "```" in test_code:
        parts = test_code.split("```")
        for part in parts:
            if "import" in part or "describe" in part:
                test_code = part.strip()
                lines = test_code.split('\n')
                if lines and lines[0].strip() in ['javascript', 'jsx', 'js']:
                    test_code = '\n'.join(lines[1:])
                break

    # Count test cases
    test_count = test_code.count("test(") + test_code.count("it(")

    print(f"✅ Generated {test_count} test cases")
    print(f"   Test file: {len(test_code)} characters")

    return {
        **state,
        "test_code": test_code,
        "step_count": state.get("step_count", 0) + 1
    }

def evaluate_quality(state: dict) -> dict:
    """
    Node 4: Quality Evaluation (NEW!)

    Analyzes generated code and assigns quality score.
    Identifies issues that need fixing.
    """
    print(f"\n{'='*60}")
    print("🔬 STEP 4: EVALUATING QUALITY")
    print(f"{'='*60}")

    code = state['component_code']
    component_name = state['component_name']
    test_code = state.get('test_code', '')
    # Basic checks (fast)
    basic_checks = {
        "has_import": "import" in code.lower(),
        "has_export": "export" in code.lower(),
        "has_function": any(x in code for x in ["const ", "function "]),
        "has_return": "return" in code.lower(),
        "has_jsx": "<" in code and ">" in code,
        "no_console": "console.log" not in code,
        "reasonable_length": len(code) > 100,
        "has_tests": len(test_code) > 50
    }

    basic_score = sum(basic_checks.values()) / len(basic_checks)

    print(f"📊 Basic Checks (score: {basic_score:.2f}):")
    for check, passed in basic_checks.items():
        status = "✅" if passed else "❌"
        print(f"   {status} {check}")

    # LLM-based evaluation (comprehensive)
    prompt = f"""Evaluate this React component code quality.

Component: {component_name}
Code:
{code[:500]}...

Rate 0.0-1.0 based on:
- Completeness (imports, exports, structure)
- Code quality (naming, structure, practices)
- Production-readiness

Respond in this format:
Score: 0.85
Issues:
- Missing prop validation
- Could add TypeScript hints

Be critical but fair."""

    print("🤔 Running LLM evaluation...")

    response = llm.invoke([HumanMessage(content=prompt)])
    evaluation = response.content

    # Parse evaluation
    llm_score = 0.5
    issues = []

    lines = evaluation.split('\n')
    for i, line in enumerate(lines):
        line = line.strip()
        if line.startswith("Score:"):
            try:
                score_text = line.split(":", 1)[1].strip()
                llm_score = float(score_text)
                llm_score = max(0.0, min(1.0, llm_score))
            except:
                pass
        elif line.startswith("-") and i > 0:
            issue = line[1:].strip()
            if issue:
                issues.append(issue)

    # Combined score (70% LLM, 30% basic)
    final_score = (llm_score * 0.7) + (basic_score * 0.3)

    print(f"\n📊 Evaluation Results:")
    print(f"   Basic Score: {basic_score:.2f}")
    print(f"   LLM Score: {llm_score:.2f}")
    print(f"   Final Score: {final_score:.2f}")
    print(f"   Issues Found: {len(issues)}")
    for issue in issues:
        print(f"      - {issue}")

    print(f"\n🔄 Iteration: {state['iteration']}/{state['max_iterations']}")

    return {
        **state,
        "quality_score": final_score,
        "quality_issues": issues if issues else ["No major issues"],
        "step_count": state.get("step_count", 0) + 1
    }


def write_files(state: dict) -> dict:
    """Node 5: Write Files (same as Day 1)"""
    print(f"\n{'='*60}")
    print("💾 STEP 5: WRITING FILES")
    print(f"{'='*60}")

    component_name = clean_component_name(state['component_name'])
    output_dir = state.get('output_dir', './generated')

    component_dir = Path(output_dir) / component_name
    component_dir.mkdir(parents=True, exist_ok=True)

    files_created = []

    # Component
    comp_file = component_dir / f"{component_name}.jsx"
    comp_file.write_text(state['component_code'], encoding='utf-8')
    files_created.append(str(comp_file))
    print(f"✅ {comp_file}")

    # CSS
    css_file = component_dir / f"{component_name}.css"
    css_file.write_text(state['css_code'], encoding='utf-8')
    files_created.append(str(css_file))
    print(f"✅ {css_file}")

    # Tests

    test_file = component_dir / f"{component_name}.test.jsx"
    test_file.write_text(state['test_code'], encoding='utf-8')
    files_created.append(str(test_file))
    print(f" {test_file}")

    # Index
    index_file = component_dir / "index.js"
    index_file.write_text(f"export {{ default }} from './{component_name}';\n", encoding='utf-8')
    files_created.append(str(index_file))
    print(f"✅ {index_file}")

    # README with quality info
    test_count = state.get('test_code', '').count('test(') + state.get("test_code", '').count('it(')
    readme = component_dir / "README.md"
    readme_content = f"""# {component_name}

Generated by DevAgent Day 2 on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Quality Metrics
- Final Score: {state.get('quality_score', 0):.2f}
- Iterations: {state.get('iteration', 1)}
- Test Cases: {test_count}
- Status: {'✅ High Quality' if state.get('quality_score', 0) >= 0.7 else '⚠️ Acceptable'}

## Original Request
{state['user_request']}

## Features
{chr(10).join(f"- {f}" for f in state.get('features', []))}

## Usage
```jsx
import {component_name} from './{component_name}';

function App() {{
  return <{component_name} />;
}}
```

## Testing
```bash
npm test {component_name}.test.jsx

### Files
- `{component_name}.jsx` - Component code
- `{component_name}.css` - Styling
- `{component_name}.test.jsx` - Test suite ({test_count} tests)
- `index.js` - Export
"""
    readme.write_text(readme_content, encoding='utf-8')
    files_created.append(str(readme))
    print(f"✅ {readme}")

    print(f"\n 📦 Created {len(files_created)} files")

    return {
        **state,
        "files_created": files_created,
        "status": "completed",
        "step_count": state.get("step_count", 0) + 1
    }


# ============================================
# ROUTING FUNCTION (NEW!)
# ============================================

def decide_next_step(state: dict) -> Literal["continue", "write", "max_reached"]:
    """
    Routing function that decides whether to continue improving or output.

    Decision logic:
    1. If max iterations reached → output what we have
    2. If quality >= 0.7 → output (good enough)
    3. Otherwise → continue improving
    """
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 3)
    quality = state.get("quality_score", 0.0)

    print(f"\n{'='*60}")
    print("🔀 ROUTING DECISION")
    print(f"{'='*60}")
    print(f"Quality Score: {quality:.2f}")
    print(f"Iteration: {iteration}/{max_iterations}")
    print(f"Threshold: 0.70")

    # Decision logic
    if iteration >= max_iterations:
        print("➡️  Decision: WRITE FILES (max iterations reached)")
        print(f"   Completed {iteration} iterations")
        return "max_reached"

    elif quality >= 0.70:
        print("➡️  Decision: WRITE FILES (quality sufficient)")
        print(f"   Quality {quality:.2f} meets threshold")
        return "write"

    else:
        print("➡️  Decision: CONTINUE IMPROVING (quality needs work)")
        print(f"   Quality {quality:.2f} below 0.70, trying iteration {iteration + 1}")
        return "continue"


# ============================================
# GRAPH CONSTRUCTION
# ============================================

def create_code_generator():
    """Assemble the code generation workflow with conditional routing."""
    workflow = StateGraph(dict)

    # Add nodes
    workflow.add_node("analyzer", analyze_request)
    workflow.add_node("generator", generate_component)
    workflow.add_node("styler", generate_styles)
    workflow.add_node('tester', generate_tests)
    workflow.add_node("evaluator", evaluate_quality)  # NEW!
    workflow.add_node("writer", write_files)

    # Linear flow up to evaluation
    workflow.set_entry_point("analyzer")
    workflow.add_edge("analyzer", "generator")
    workflow.add_edge("generator", "styler")
    workflow.add_edge("styler", "tester")
    workflow.add_edge("tester", "evaluator")

    # CONDITIONAL EDGE (NEW!)
    # After evaluation, decide what to do
    workflow.add_conditional_edges(
        "evaluator",          # Source node
        decide_next_step,     # Routing function
        {
            "continue": "generator",    # Loop back to improve!
            "write": "writer",          # Quality sufficient
            "max_reached": "writer"     # Give up gracefully
        }
    )

    # Final edge
    workflow.add_edge("writer", END)

    return workflow.compile()


# ============================================
# MAIN EXECUTION
# ============================================

def main(request: str = None, output_dir: str = "./generated", max_iterations: int = 3):
    """Main entry point for Day 2 code generator."""
    print("\n🤖 DevAgent v2.0 - Day 2: Self-Correcting Generator")
    print("Learning: Conditional Routing & Code Quality")
    print("=" * 60)

    print_model_info()

    print("\n🔨 Building self-correcting agent...")
    app = create_code_generator()
    print("✅ Agent ready with quality evaluation!")

    if not request:
        request = "Create a modern login form component with email, password fields, and submit button. Include form validation."

    initial_state = {
        "user_request": request,
        "messages": [],
        "component_name": "",
        "features": [],
        "component_code": "",
        "css_code": "",
        "test_code": "",
        "quality_score": 0.0,
        "quality_issues": [],
        "iteration": 0,
        "max_iterations": max_iterations,
        "output_dir": output_dir,
        "files_created": [],
        "step_count": 0,
        "status": "started"
    }

    print(f"\n⚙️  Configuration:")
    print(f"   Max Iterations: {max_iterations}")
    print(f"   Quality Threshold: 0.70")

    print(f"\n📝 Request: {request}")
    print("\n🚀 Starting self-correcting generation...")

    try:
        final_state = app.invoke(initial_state)

        # Results
        print(f"\n{'='*60}")
        print("✨ CODE GENERATION COMPLETE!")
        print(f"{'='*60}")
        print(f"📊 Statistics:")
        print(f"   Component: {final_state['component_name']}")
        print(f"   Iterations: {final_state['iteration']}")
        print(f"   Final Quality: {final_state['quality_score']:.2f}")
        print(f"   Files Created: {len(final_state['files_created'])}")
        print(f"   Total Steps: {final_state['step_count']}")

        if final_state['quality_score'] >= 0.70:
            print(f"\n🎯 Quality: EXCELLENT - Threshold met!")
        else:
            print(f"\n⚠️  Quality: ACCEPTABLE - Max iterations reached")

        print(f"\n📁 Generated Files:")
        for f in final_state['files_created']:
            print(f"   ✅ {f}")

        print(f"\n💡 Day 2 Learning:")
        print(f"   - Agent made {final_state['iteration']} improvement attempts")
        print(f"   - Quality evaluation guided the process")
        print(f"   - Conditional routing enabled adaptive behavior")
        print(f"   - This is self-correcting AI in action!")

        print(f"\n🚀 Tomorrow (Day 3):")
        print(f"   - Tool integration (code search)")
        print(f"   - Stack Overflow & GitHub lookup")
        print(f"   - Learning from external sources")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    import sys

    request = sys.argv[1] if len(sys.argv) > 1 else None
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "./generated"
    max_iterations = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    main(request, output_dir, max_iterations)