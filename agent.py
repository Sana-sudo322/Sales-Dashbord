"""
LangGraph-based Agent for Data Cleaning and Dashboard Generation
"""

import os
import json
import pandas as pd
from pathlib import Path
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

# Load environment variables
load_dotenv()

# Initialize the Google Generative AI model
llm = ChatGoogleGenerativeAI(
    model="gemini-pro",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.7
)


class AgentState(TypedDict):
    """State for the agent workflow"""
    messages: Annotated[list, add_messages]
    csv_file: str
    data: pd.DataFrame
    data_cleaning_report: str
    dashboard_script: str
    status: str


def load_csv_node(state: AgentState) -> AgentState:
    """Load CSV file into memory"""
    try:
        csv_path = state.get("csv_file", "Clothing Sales Data.csv")
        
        if not Path(csv_path).exists():
            state["status"] = f"Error: CSV file '{csv_path}' not found"
            return state
        
        df = pd.read_csv(csv_path)
        state["data"] = df
        state["status"] = f"Successfully loaded CSV with {len(df)} rows and {len(df.columns)} columns"
        
        # Add message about data loaded
        state["messages"].append(HumanMessage(
            content=f"Loaded CSV data: {len(df)} rows, {len(df.columns)} columns. Columns: {', '.join(df.columns.tolist())}"
        ))
        
        return state
    except Exception as e:
        state["status"] = f"Error loading CSV: {str(e)}"
        return state


def analyze_data_quality_node(state: AgentState) -> AgentState:
    """Analyze data quality and identify cleaning needs"""
    try:
        df = state.get("data")
        if df is None:
            state["status"] = "No data loaded"
            return state
        
        # Analyze data quality
        analysis = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "duplicate_rows": df.duplicated().sum(),
            "data_types": df.dtypes.astype(str).to_dict(),
            "numeric_columns": df.select_dtypes(include=['number']).columns.tolist(),
            "categorical_columns": df.select_dtypes(include=['object']).columns.tolist()
        }
        
        # Get summary statistics
        analysis["summary_stats"] = df.describe().to_dict()
        
        # Prepare prompt for LLM to suggest cleaning steps
        prompt = f"""
        Analyze this CSV data quality report and suggest specific data cleaning steps needed:
        
        Data Quality Report:
        {json.dumps(analysis, indent=2, default=str)}
        
        Provide specific recommendations for:
        1. Handling missing values
        2. Removing duplicates
        3. Data type conversions
        4. Outlier handling
        5. Any categorical standardization needed
        """
        
        response = llm.invoke([HumanMessage(content=prompt)])
        
        state["data_cleaning_report"] = response.content
        state["messages"].append(response)
        state["status"] = "Data quality analysis completed"
        
        return state
    except Exception as e:
        state["status"] = f"Error in data quality analysis: {str(e)}"
        return state


def clean_data_node(state: AgentState) -> AgentState:
    """Perform actual data cleaning"""
    try:
        df = state.get("data")
        if df is None:
            state["status"] = "No data to clean"
            return state
        
        # Data cleaning operations
        
        # 1. Handle missing values
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype in ['float64', 'int64']:
                    df[col].fillna(df[col].mean(), inplace=True)
                else:
                    df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown", inplace=True)
        
        # 2. Remove duplicates
        initial_rows = len(df)
        df.drop_duplicates(inplace=True)
        removed_duplicates = initial_rows - len(df)
        
        # 3. Convert date columns
        date_columns = ['saleDate']  # Adjust based on your columns
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        # 4. Strip whitespace from string columns
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].str.strip() if df[col].dtype == 'object' else df[col]
        
        # 5. Ensure numeric columns are numeric
        numeric_cols = df.select_dtypes(include=['object']).columns
        for col in ['quantity', 'unitPrice', 'costPrice', 'totalAmount', 'totalCost']:
            if col in df.columns and df[col].dtype == 'object':
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        state["data"] = df
        cleaning_summary = f"Cleaning completed: Removed {removed_duplicates} duplicate rows. Data now has {len(df)} rows."
        state["status"] = cleaning_summary
        
        state["messages"].append(HumanMessage(content=cleaning_summary))
        
        return state
    except Exception as e:
        state["status"] = f"Error during data cleaning: {str(e)}"
        return state


def generate_dashboard_node(state: AgentState) -> AgentState:
    """Generate Streamlit dashboard script based on user requirements"""
    try:
        df = state.get("data")
        columns = df.columns.tolist() if df is not None else []
        
        prompt = f"""
        Create a beautiful Streamlit dashboard script for a clothing sales dataset.
        
        Requirements:
        - Use green, blue, red, orange, and pink colors mainly
        - Include 2 bar charts
        - Include 2 line charts
        - Include 2 pie charts
        - Include 1 donut chart
        - Add other related visualizations if possible
        - The data has already been cleaned
        
        Available columns: {columns}
        
        Create a complete, production-ready Streamlit dashboard script that:
        1. Imports necessary libraries (streamlit, plotly, pandas)
        2. Reads the cleaned CSV file
        3. Creates all required visualizations with specified colors
        4. Uses proper layout with columns and tabs
        5. Adds filters/dropdowns for interactivity
        6. Includes KPIs and metrics
        
        Color palette:
        - Green: '#2ECC71'
        - Blue: '#3498DB'
        - Red: '#E74C3C'
        - Orange: '#F39C12'
        - Pink: '#FF69B4'
        
        Generate ONLY the complete Python code for the dashboard.
        """
        
        response = llm.invoke([HumanMessage(content=prompt)])
        
        dashboard_code = response.content
        state["dashboard_script"] = dashboard_code
        state["messages"].append(response)
        state["status"] = "Dashboard script generated successfully"
        
        return state
    except Exception as e:
        state["status"] = f"Error generating dashboard: {str(e)}"
        return state


def save_dashboard_node(state: AgentState) -> AgentState:
    """Save the generated dashboard script to a file"""
    try:
        dashboard_code = state.get("dashboard_script")
        if not dashboard_code:
            state["status"] = "No dashboard script to save"
            return state
        
        # Clean up the code if it has markdown formatting
        if "```python" in dashboard_code:
            dashboard_code = dashboard_code.split("```python")[1].split("```")[0].strip()
        elif "```" in dashboard_code:
            dashboard_code = dashboard_code.split("```")[1].split("```")[0].strip()
        
        output_file = "dashboard.py"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(dashboard_code)
        
        state["status"] = f"Dashboard script saved to {output_file}"
        state["messages"].append(HumanMessage(content=f"Dashboard saved to {output_file}"))
        
        return state
    except Exception as e:
        state["status"] = f"Error saving dashboard: {str(e)}"
        return state


def finalize_node(state: AgentState) -> AgentState:
    """Finalize the workflow"""
    state["status"] = "Agent workflow completed successfully!"
    state["messages"].append(HumanMessage(
        content="""
        Agent Workflow Complete!
        
        Steps completed:
        1. ✓ Loaded CSV data
        2. ✓ Analyzed data quality
        3. ✓ Cleaned data
        4. ✓ Generated dashboard script
        5. ✓ Saved dashboard
        
        You can now run the dashboard with: streamlit run dashboard.py
        """
    ))
    return state


def create_agent_graph():
    """Create the LangGraph workflow"""
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("load_csv", load_csv_node)
    workflow.add_node("analyze_quality", analyze_data_quality_node)
    workflow.add_node("clean_data", clean_data_node)
    workflow.add_node("generate_dashboard", generate_dashboard_node)
    workflow.add_node("save_dashboard", save_dashboard_node)
    workflow.add_node("finalize", finalize_node)
    
    # Add edges
    workflow.add_edge("load_csv", "analyze_quality")
    workflow.add_edge("analyze_quality", "clean_data")
    workflow.add_edge("clean_data", "generate_dashboard")
    workflow.add_edge("generate_dashboard", "save_dashboard")
    workflow.add_edge("save_dashboard", "finalize")
    workflow.add_edge("finalize", END)
    
    # Set entry point
    workflow.set_entry_point("load_csv")
    
    return workflow.compile()


def run_agent(csv_file: str = "Clothing Sales Data.csv", user_prompt: str = None):
    """Run the agent workflow"""
    
    # Create the compiled graph
    graph = create_agent_graph()
    
    # Initialize state
    initial_state: AgentState = {
        "messages": [HumanMessage(content=user_prompt or "Create a colorful Streamlit dashboard for the clothing sales data")],
        "csv_file": csv_file,
        "data": None,
        "data_cleaning_report": "",
        "dashboard_script": "",
        "status": "Starting agent workflow..."
    }
    
    print("=" * 80)
    print("LANGGRAPH AGENT WORKFLOW - CLOTHING SALES DASHBOARD")
    print("=" * 80)
    print(f"\nUser Prompt: {user_prompt}\n")
    
    # Execute the graph
    for step in graph.stream(initial_state):
        node_name = list(step.keys())[0]
        state = step[node_name]
        print(f"\n[{node_name.upper()}] {state.get('status', 'Processing...')}")
    
    print("\n" + "=" * 80)
    print("WORKFLOW COMPLETED")
    print("=" * 80)
    
    return state


if __name__ == "__main__":
    user_prompt = """
    I have a CSV with clothing sales data. 
    I want to make a colorful Streamlit dashboard using green, blue, red, orange, and pink colors mainly.
    Include 2 bar charts, 2 line charts, 2 pie charts, 1 donut chart, and add some other related graphs if possible.
    But before making graphs and charts, clean the data.
    """
    
    final_state = run_agent(csv_file="Clothing Sales Data.csv", user_prompt=user_prompt)
