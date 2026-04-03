"""
Day 1: State Machines & Code Generation
Dev Agent - Building a Lovable Clone
"""




from typing import Annotated, List
import operator
import sys
import re
from pathlib import Path
from datetime import datetime

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent / "src"))

from shared.config import settings
from shared.models import get_llm, print_model_info




def clean_component_name(name: str) -> str:
    """
    Clean Component name to ensure it's a valid filename

    Removes:
    - Markdown formatting (**bold**, *italic*)
    - Special characters invalid filenames
    - Extra whitespace

    Returns PascalCase filename
    """

    # Remove markdown Formatting
    name = name.replace('**', '')
    name = name.replace('*', '')
    name = name.replace('`', '')

    # Remove quotes
    name = name.replace('"', '')
    name = name.replace("'", '')

    # Remove Whitespaces
    name = name.strip()


    # Remove any remaining special characters (keep only alphanumeric)
    name = re.sub(r'[^a-zA-Z0-9]', '', name)

    # Ensure first letter is uppercase

    if name and name[0].islower():
        name = name[0].upper() + name[1:]

    if not name:
        name = "CustomeComponent"

    return name


class CodeGenState(BaseModel):
    """ State for code generation """

    user_request: str = Field( description="User's component description")
    messages: Annotated[List, operator.add] = Field(default_factory=list)
    component_name: str = Field(default="")
    component_type: str = Field(default="")
    features: List[str] = Field(default_factory=list)
    styling: str = Field(default="css")
    component_code: str = Field(default="")
    css_code: str = Field(default="")
    output_dir: str = Field(default="./generated")
    file_created: List[str] = Field(default_factory=list)
    step_count: int = Field(default=0)
    status: str = Field(default="started")

    class Config:
        arbitrary_types_allowed = True




llm = get_llm()


def analyze_request(state: dict) -> dict:
    """
    Node 1: Analyze User Request
    """

    print(f"\n{'='*60}")
    print("🎯 STEP 1: ANALYZING REQUEST")
    print(f"{'=' * 60}")
    print(f"Request: {state['user_request']}")

    prompt = f"""Analyze this component request: "{state['user_request']}"

    Extract and format as (no markdown formatting, plain text only):
    Component Name: LoginForm
    Type: functional
    Features:
    - email input field
    - password input field
    - submit button
    Styling: css

    Be specific and use plain text (no bold, no asterisks)."""

    print("🤔 Analyzing requirements...")

    response = llm.invoke([HumanMessage(content=prompt)])
    analysis = response.content

    print(f"\nRaw analysis:\n{analysis}\n")

    # Parse response with robust cleaning
    lines = analysis.split('\n')
    component_name = "CustomComponent"
    features = []

    for line in lines:
        line = line.strip()

        # Extract Component Name
        if 'Component name:' in line or 'component name:' in line.lower():
            # Get everything after colon
            parts = line.split(":", 1)
            if len(parts) > 1:
                raw_name = parts[1].strip()
                # Clean it thoroughly
                component_name = clean_component_name(raw_name)
                print(f" Extracted name: '{raw_name}' -> Cleaned '{component_name}'")
        # Extracted features (lines starting with -)
        elif line.startswith('-'):
            feature = line[1:].strip()
            if feature:
                features.append(feature)

    print(f"\n 📋 Analysis Complete:")
    print(f" Component: {component_name}")
    print(f" Features: {len(features)}")

    for i, f in enumerate(features, 1):
        print(f" {i}. {f}")

    return {
        "user_request": state.get("user_request"),
        "component_name": component_name,
        "component_type": "functional",
        "features": features,
        "styling": "css",
        "step_count": state.get("step_count", 0) + 1
    }



def generate_component(state: dict) -> dict:
    """Node 2: Generate React Component Code"""
    print(f"\n{'=' * 60}")
    print("⚡ STEP 2: GENERATING COMPONENT")
    print(f"{'=' * 60}")
    print(f"Generating: {state['component_name']}")

    features_list = "\n".join(f"- {f}" for f in state.get('features', []))

    prompt = f"""Generate a complete React functional component.

    Component Name: {state['component_name']}
    Features needed:
    {features_list}

    Create production-ready code with:
    - Proper imports (React, useState if needed)
    - Clean JSX
    - Props with default values
    - Export statement

    Output only the code, no explanations, no markdown fences."""

    print("🤔 Generating React code...")

    response = llm.invoke([HumanMessage(content=prompt)])
    code = response.content

    # Clean up markdown fences if present
    if "```" in code:
        parts = code.split("```")
        for part in parts:
            if "import" in part or "export" in part:
                code = part.strip()
                # Remove language identifier line
                lines = code.split('\n')
                if lines and lines[0].strip() in ['javascript', 'jsx', 'react', 'js']:
                    code = '\n'.join(lines[1:])
                break

    print(f"✅ Generated {len(code)} characters of code")
    print(f"   Preview: {code[:100]}...")

    return {
        "user_request": state.get("user_request"),
        "component_name": state.get("component_name"),
        "component_code": code,
        "step_count": state.get("step_count", 0) + 1
    }


def generate_styles(state: dict) -> dict:
    """Node 3: Generate CSS/Styling"""
    print(f"\n{'=' * 60}")
    print("🎨 STEP 3: GENERATING STYLES")
    print(f"STATE: {state}")
    print(f"{'=' * 60}")

    component_name = state['component_name']

    # Create a CSS-friendly class name (lowercase with hyphens)
    css_class = re.sub(r'([A-Z])', r'-\1', component_name).lower().lstrip('-')

    prompt = f"""Generate modern CSS for the {component_name} React component.

    Use class name: .{css_class}

    Include:
    - Component-specific styles
    - Responsive design
    - Modern CSS (flexbox/grid)
    - Hover effects where appropriate

    Output only the CSS, no explanations, no markdown."""

    print(f"🤔 Generating CSS (class: .{css_class})...")

    response = llm.invoke([HumanMessage(content=prompt)])
    css = response.content

    # Clean up markdown fences
    if "```" in css:
        parts = css.split("```")
        for part in parts:
            if "{" in part and "}" in part:
                css = part.strip()
                # Remove language identifier
                lines = css.split('\n')
                if lines and lines[0].strip() in ['css']:
                    css = '\n'.join(lines[1:])
                break

    print(f"✅ Generated {len(css)} characters of CSS")

    return {
        "user_request": state.get("user_request"),
        "component_name": component_name,
        "component_code": state.get("component_code"),
        "css_code": css,
        "step_count": state.get("step_count", 0) + 1
    }


def write_files(state: dict) -> dict:
    """Node 4: Write Files to Disk"""
    print(f"\n{'=' * 60}")
    print("💾 STEP 4: WRITING FILES")
    print(f"{'=' * 60}")

    component_name = state['component_name']
    output_dir = state.get('output_dir', './generated')

    # Extra validation: ensure component name is clean
    component_name = clean_component_name(component_name)
    print(f"   Component name (validated): {component_name}")

    # Create component directory
    try:
        component_dir = Path(output_dir) / component_name
        print(f"   Creating directory: {component_dir}")
        component_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"   ❌ Error creating directory: {e}")
        print(f"   Output dir: {output_dir}")
        print(f"   Component name: '{component_name}'")
        raise

    files_created = []

    # Write component file
    try:
        component_file = component_dir / f"{component_name}.jsx"
        component_file.write_text(state['component_code'], encoding='utf-8')
        files_created.append(str(component_file))
        print(f"✅ Created: {component_file}")
    except Exception as e:
        print(f"❌ Error writing component file: {e}")
        raise

    # Write CSS file
    try:
        css_file = component_dir / f"{component_name}.css"
        css_file.write_text(state['css_code'], encoding='utf-8')
        files_created.append(str(css_file))
        print(f"✅ Created: {css_file}")
    except Exception as e:
        print(f"❌ Error writing CSS file: {e}")
        raise

    # Write index.js
    try:
        index_file = component_dir / "index.js"
        index_content = f"export {{ default }} from './{component_name}';\n"
        index_file.write_text(index_content, encoding='utf-8')
        files_created.append(str(index_file))
        print(f"✅ Created: {index_file}")
    except Exception as e:
        print(f"❌ Error writing index file: {e}")
        raise

    # Write README
    try:
        readme_file = component_dir / "README.md"
        readme_content = f"""# {component_name}

    Generated by DevAgent on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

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

    ## Files
    - `{component_name}.jsx` - Component code
    - `{component_name}.css` - Styling
    - `index.js` - Export
    """
        readme_file.write_text(readme_content, encoding='utf-8')
        files_created.append(str(readme_file))
        print(f"✅ Created: {readme_file}")
    except Exception as e:
        print(f"❌ Error writing README: {e}")
        raise

    print(f"\n📦 Created {len(files_created)} files in {component_dir}")

    return {
        "user_request": state.get("user_request"),
        "files_created": files_created,
        "status": "completed",
        "component_name": component_name,
        "step_count": state.get("step_count", 0) + 1
    }


# ============================================
# GRAPH CONSTRUCTION
# ============================================

def create_code_generator():
    """Assemble the code generation workflow."""
    workflow = StateGraph(dict)

    # Add nodes
    workflow.add_node("analyzer", analyze_request)
    workflow.add_node("code_generator", generate_component)
    workflow.add_node("style_generator", generate_styles)
    workflow.add_node("file_writer", write_files)

    # Define linear flow
    workflow.set_entry_point("analyzer")
    workflow.add_edge("analyzer", "code_generator")
    workflow.add_edge("code_generator", "style_generator")
    workflow.add_edge("style_generator", "file_writer")
    workflow.add_edge("file_writer", END)

    return workflow.compile()


# ============================================
# MAIN EXECUTION
# ============================================

def main(request: str = None, output_dir: str = "./generated"):
    """Main entry point for Day 1 code generator."""
    print("\n🤖 DevAgent v1.0 - Day 1: React Component Generator")
    print("Building your Lovable clone, one day at a time!")
    print("=" * 60)

    print_model_info()

    print("\n🔨 Building code generation graph...")
    app = create_code_generator()
    print("✅ Agent ready!")

    # Default request
    if not request:
        request = "Create a modern pricing card component with three tiers (Basic, Pro, Enterprise). Include a popular badge on the middle tier and call-to-action buttons."

    initial_state = {
        "user_request": request,
        "messages": [],
        "component_name": "",
        "component_type": "",
        "features": [],
        "styling": "css",
        "component_code": "",
        "css_code": "",
        "output_dir": output_dir,
        "files_created": [],
        "step_count": 0,
        "status": "started"
    }

    print(f"\n📝 Request:")
    print(f'   "{request}"')
    print(f"\n📂 Output Directory: {output_dir}")

    print("\n🚀 Starting code generation...")

    try:
        final_state = app.invoke(initial_state)

        # Results
        print(f"\n{'=' * 60}")
        print("✨ CODE GENERATION COMPLETE!")
        print(f"{'=' * 60}")
        print(f"📊 Statistics:")
        print(f"   Component: {final_state['component_name']}")
        print(f"   Features: {len(final_state.get('features', []))}")
        print(f"   Files Created: {len(final_state['files_created'])}")
        print(f"   Total Steps: {final_state['step_count']}")
        print(f"   Status: {final_state['status']}")

        print(f"\n📁 Generated Files:")
        for file_path in final_state['files_created']:
            print(f"   ✅ {file_path}")

        print(f"\n💡 Next Steps:")
        print(f"   1. Open {final_state['component_name']} folder")
        print(f"   2. Review the generated code")
        print(f"   3. Import and use in your React app!")

        print(f"\n🎓 Day 1 Complete!")
        print(f"   Tomorrow: Quality evaluation & self-correction")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n🔧 Troubleshooting:")
        print("- Check that Ollama is running: ollama serve")
        print("- Verify .env file configuration")
        print("- Check file permissions for 'generated' folder")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    import sys

    # Parse command line arguments
    request = None
    output_dir = "./generated"

    if len(sys.argv) > 1:
        request = sys.argv[1]
    if len(sys.argv) > 2:
        output_dir = sys.argv[2]

    main(request, output_dir)




