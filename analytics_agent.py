"""
Analytics Agent - Agentic Workflow Demo
=======================================
An AI-powered analytics agent that autonomously queries data,
identifies trends, runs statistical analysis, and generates
executive-ready insight reports.

Built with Claude API + Tool Use (no LangChain dependency)

Author: Vineet Dalal
GitHub: github.com/vineetbuilds
"""

import anthropic
import json
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os


# ============================================================
# STEP 1: Create a sample database (simulates real business data)
# ============================================================

def create_sample_database(db_path="analytics_data.db"):
    """Creates a sample subscriber/revenue database for the agent to query."""
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Drop tables if they exist
    cursor.execute("DROP TABLE IF EXISTS daily_metrics")
    cursor.execute("DROP TABLE IF EXISTS channel_performance")
    cursor.execute("DROP TABLE IF EXISTS customer_segments")
    
    # Daily business metrics
    cursor.execute("""
        CREATE TABLE daily_metrics (
            date TEXT,
            new_subscribers INTEGER,
            churned_subscribers INTEGER,
            revenue REAL,
            marketing_spend REAL,
            support_tickets INTEGER,
            avg_resolution_time_hours REAL
        )
    """)
    
    # Channel performance
    cursor.execute("""
        CREATE TABLE channel_performance (
            date TEXT,
            channel TEXT,
            impressions INTEGER,
            clicks INTEGER,
            conversions INTEGER,
            spend REAL
        )
    """)
    
    # Customer segments
    cursor.execute("""
        CREATE TABLE customer_segments (
            segment_name TEXT,
            total_customers INTEGER,
            avg_tenure_months REAL,
            avg_monthly_revenue REAL,
            churn_rate REAL,
            satisfaction_score REAL
        )
    """)
    
    # Generate 90 days of daily metrics with realistic patterns
    np.random.seed(42)
    base_date = datetime(2026, 1, 1)
    
    for i in range(90):
        date = (base_date + timedelta(days=i)).strftime("%Y-%m-%d")
        day_of_week = (base_date + timedelta(days=i)).weekday()
        
        # Simulate seasonal patterns and a churn spike in March
        is_march = i >= 59
        weekend_factor = 0.7 if day_of_week >= 5 else 1.0
        
        new_subs = int(np.random.normal(150 * weekend_factor, 20))
        churned = int(np.random.normal(45 if not is_march else 75, 10))
        revenue = round(np.random.normal(125000, 15000) * weekend_factor, 2)
        mktg_spend = round(np.random.normal(18000, 3000), 2)
        tickets = int(np.random.normal(320 if not is_march else 480, 40))
        resolution = round(np.random.normal(4.2 if not is_march else 6.8, 0.8), 1)
        
        cursor.execute(
            "INSERT INTO daily_metrics VALUES (?, ?, ?, ?, ?, ?, ?)",
            (date, max(new_subs, 0), max(churned, 0), revenue, mktg_spend, 
             max(tickets, 0), max(resolution, 0.5))
        )
    
    # Channel performance data
    channels = ["Paid Search", "Social Media", "Email", "Display", "Referral"]
    for i in range(90):
        date = (base_date + timedelta(days=i)).strftime("%Y-%m-%d")
        for channel in channels:
            if channel == "Paid Search":
                impressions = int(np.random.normal(50000, 8000))
                ctr = np.random.normal(0.035, 0.005)
                conv_rate = np.random.normal(0.08, 0.015)
                spend = round(np.random.normal(5000, 800), 2)
            elif channel == "Social Media":
                impressions = int(np.random.normal(80000, 15000))
                ctr = np.random.normal(0.012, 0.003)
                conv_rate = np.random.normal(0.03, 0.008)
                spend = round(np.random.normal(4000, 600), 2)
            elif channel == "Email":
                impressions = int(np.random.normal(25000, 4000))
                ctr = np.random.normal(0.045, 0.008)
                conv_rate = np.random.normal(0.12, 0.02)
                spend = round(np.random.normal(1500, 300), 2)
            elif channel == "Display":
                impressions = int(np.random.normal(120000, 20000))
                ctr = np.random.normal(0.008, 0.002)
                conv_rate = np.random.normal(0.02, 0.005)
                spend = round(np.random.normal(6000, 1000), 2)
            else:  # Referral
                impressions = int(np.random.normal(10000, 2000))
                ctr = np.random.normal(0.06, 0.01)
                conv_rate = np.random.normal(0.15, 0.03)
                spend = round(np.random.normal(800, 200), 2)
            
            clicks = int(impressions * max(ctr, 0.001))
            conversions = int(clicks * max(conv_rate, 0.005))
            
            cursor.execute(
                "INSERT INTO channel_performance VALUES (?, ?, ?, ?, ?, ?)",
                (date, channel, max(impressions, 0), max(clicks, 0), 
                 max(conversions, 0), spend)
            )
    
    # Customer segments
    segments = [
        ("Premium", 15000, 36.5, 89.99, 0.02, 8.7),
        ("Standard", 45000, 18.2, 49.99, 0.05, 7.2),
        ("Basic", 30000, 8.7, 29.99, 0.09, 6.1),
        ("Trial", 12000, 1.2, 9.99, 0.35, 5.5),
        ("Win-Back", 8000, 24.0, 39.99, 0.12, 6.8),
    ]
    
    for seg in segments:
        cursor.execute("INSERT INTO customer_segments VALUES (?, ?, ?, ?, ?, ?)", seg)
    
    conn.commit()
    conn.close()
    print(f"Sample database created: {db_path}")


# ============================================================
# STEP 2: Define the tools the agent can use
# ============================================================

TOOLS = [
    {
        "name": "run_sql_query",
        "description": "Executes a SQL query against the analytics database containing three tables: daily_metrics (date, new_subscribers, churned_subscribers, revenue, marketing_spend, support_tickets, avg_resolution_time_hours), channel_performance (date, channel, impressions, clicks, conversions, spend), and customer_segments (segment_name, total_customers, avg_tenure_months, avg_monthly_revenue, churn_rate, satisfaction_score). Returns the results as a formatted table.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The SQL query to execute"
                },
                "purpose": {
                    "type": "string",
                    "description": "Brief description of why this query is being run"
                }
            },
            "required": ["query", "purpose"]
        }
    },
    {
        "name": "run_statistical_analysis",
        "description": "Runs statistical analysis on provided data. Supports: trend detection (linear regression on time series), comparison (t-test between two groups), correlation (between two variables), and summary statistics.",
        "input_schema": {
            "type": "object",
            "properties": {
                "analysis_type": {
                    "type": "string",
                    "enum": ["trend", "comparison", "correlation", "summary"],
                    "description": "Type of statistical analysis to perform"
                },
                "data": {
                    "type": "string",
                    "description": "JSON string of the data to analyze"
                },
                "description": {
                    "type": "string",
                    "description": "What this analysis is investigating"
                }
            },
            "required": ["analysis_type", "data", "description"]
        }
    },
    {
        "name": "generate_report",
        "description": "Generates a formatted executive report with findings, insights, and recommendations. Call this when analysis is complete and you're ready to present findings.",
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Report title"
                },
                "sections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "heading": {"type": "string"},
                            "content": {"type": "string"}
                        },
                        "required": ["heading", "content"]
                    },
                    "description": "Report sections with headings and content"
                }
            },
            "required": ["title", "sections"]
        }
    }
]


# ============================================================
# STEP 3: Implement the tool functions
# ============================================================

def execute_sql_query(query, purpose, db_path="analytics_data.db"):
    """Executes SQL and returns results as formatted string."""
    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        result = f"Query purpose: {purpose}\n"
        result += f"Rows returned: {len(df)}\n\n"
        result += df.to_string(index=False)
        return result
    except Exception as e:
        return f"Error executing query: {str(e)}"


def run_statistical_analysis(analysis_type, data_str, description):
    """Runs statistical analysis on provided data."""
    from scipy import stats
    
    try:
        data = json.loads(data_str)
        result = f"Analysis: {description}\n"
        result += f"Type: {analysis_type}\n\n"
        
        if analysis_type == "trend":
            values = data.get("values", [])
            x = np.arange(len(values))
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, values)
            
            direction = "increasing" if slope > 0 else "decreasing"
            significance = "statistically significant" if p_value < 0.05 else "not statistically significant"
            
            result += f"Trend direction: {direction}\n"
            result += f"Slope: {slope:.4f} per period\n"
            result += f"R-squared: {r_value**2:.4f}\n"
            result += f"P-value: {p_value:.6f}\n"
            result += f"Significance: {significance}\n"
            result += f"Interpretation: The trend is {direction} at a rate of {slope:.2f} per period, "
            result += f"explaining {r_value**2*100:.1f}% of the variance."
            
        elif analysis_type == "comparison":
            group_a = data.get("group_a", [])
            group_b = data.get("group_b", [])
            t_stat, p_value = stats.ttest_ind(group_a, group_b)
            
            mean_a = np.mean(group_a)
            mean_b = np.mean(group_b)
            pct_diff = ((mean_b - mean_a) / mean_a) * 100
            
            result += f"Group A mean: {mean_a:.2f}\n"
            result += f"Group B mean: {mean_b:.2f}\n"
            result += f"Difference: {pct_diff:+.1f}%\n"
            result += f"T-statistic: {t_stat:.4f}\n"
            result += f"P-value: {p_value:.6f}\n"
            result += f"Significant difference: {'Yes' if p_value < 0.05 else 'No'}"
            
        elif analysis_type == "correlation":
            var_a = data.get("variable_a", [])
            var_b = data.get("variable_b", [])
            corr, p_value = stats.pearsonr(var_a, var_b)
            
            strength = "strong" if abs(corr) > 0.7 else "moderate" if abs(corr) > 0.4 else "weak"
            direction = "positive" if corr > 0 else "negative"
            
            result += f"Correlation coefficient: {corr:.4f}\n"
            result += f"P-value: {p_value:.6f}\n"
            result += f"Interpretation: {strength} {direction} correlation"
            
        elif analysis_type == "summary":
            values = data.get("values", [])
            result += f"Count: {len(values)}\n"
            result += f"Mean: {np.mean(values):.2f}\n"
            result += f"Median: {np.median(values):.2f}\n"
            result += f"Std Dev: {np.std(values):.2f}\n"
            result += f"Min: {np.min(values):.2f}\n"
            result += f"Max: {np.max(values):.2f}\n"
            result += f"25th percentile: {np.percentile(values, 25):.2f}\n"
            result += f"75th percentile: {np.percentile(values, 75):.2f}"
        
        return result
    except Exception as e:
        return f"Error in analysis: {str(e)}"


def generate_report(title, sections):
    """Generates a formatted report and saves to file."""
    
    report = f"\n{'='*70}\n"
    report += f"  {title.upper()}\n"
    report += f"  Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}\n"
    report += f"{'='*70}\n\n"
    
    for i, section in enumerate(sections, 1):
        report += f"\n{i}. {section['heading'].upper()}\n"
        report += f"{'-'*50}\n"
        report += f"{section['content']}\n"
    
    report += f"\n{'='*70}\n"
    report += "  END OF REPORT\n"
    report += f"{'='*70}\n"
    
    # Save to file
    filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(filename, "w") as f:
        f.write(report)
    
    return f"Report generated and saved to {filename}\n\n{report}"


def process_tool_call(tool_name, tool_input):
    """Routes tool calls to the appropriate function."""
    if tool_name == "run_sql_query":
        return execute_sql_query(tool_input["query"], tool_input["purpose"])
    elif tool_name == "run_statistical_analysis":
        return run_statistical_analysis(
            tool_input["analysis_type"], 
            tool_input["data"], 
            tool_input["description"]
        )
    elif tool_name == "generate_report":
        return generate_report(tool_input["title"], tool_input["sections"])
    else:
        return f"Unknown tool: {tool_name}"


# ============================================================
# STEP 4: The Agentic Loop - this is the core of the workflow
# ============================================================

def run_analytics_agent(user_question, max_iterations=15):
    """
    The main agentic loop. 
    
    The agent receives a question, decides what tools to use,
    executes them, reviews the results, and keeps going until
    it has enough information to generate a final report.
    
    This is what makes it 'agentic' - the AI decides the steps,
    not the developer.
    """
    
    client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY env variable
    
    system_prompt = """You are a senior analytics agent. Your job is to autonomously 
    investigate business questions by querying data, running statistical analyses, 
    and generating executive-ready insight reports.

    Your approach:
    1. Start by understanding what data is available (query the tables)
    2. Pull the relevant data to answer the question
    3. Run statistical analyses to validate what you see in the data
    4. Generate a clear, actionable report with findings and recommendations

    Be thorough but efficient. Don't run unnecessary queries. When you have enough 
    information to answer the question confidently, generate the report.
    
    Important: Always ground your findings in the actual data. If a trend isn't 
    statistically significant, say so. If the data is insufficient, flag it."""

    messages = [{"role": "user", "content": user_question}]
    
    print(f"\n{'='*70}")
    print(f"  ANALYTICS AGENT STARTED")
    print(f"  Question: {user_question}")
    print(f"{'='*70}\n")
    
    for iteration in range(max_iterations):
        print(f"\n--- Agent Step {iteration + 1} ---")
        
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,
            system=system_prompt,
            tools=TOOLS,
            messages=messages
        )
        
        # Check if the agent is done (no more tool calls)
        if response.stop_reason == "end_turn":
            # Extract final text response
            final_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    final_text += block.text
            
            print(f"\n{'='*70}")
            print(f"  AGENT COMPLETED in {iteration + 1} steps")
            print(f"{'='*70}")
            
            if final_text:
                print(f"\nAgent's final summary:\n{final_text}")
            
            return final_text
        
        # Process tool calls
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                tool_name = block.name
                tool_input = block.input
                
                print(f"  Tool: {tool_name}")
                if tool_name == "run_sql_query":
                    print(f"  Purpose: {tool_input.get('purpose', 'N/A')}")
                    print(f"  Query: {tool_input.get('query', 'N/A')[:100]}...")
                elif tool_name == "run_statistical_analysis":
                    print(f"  Analysis: {tool_input.get('description', 'N/A')}")
                elif tool_name == "generate_report":
                    print(f"  Report: {tool_input.get('title', 'N/A')}")
                
                # Execute the tool
                result = process_tool_call(tool_name, tool_input)
                
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })
        
        # Add assistant response and tool results to conversation
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})
    
    print("\nAgent reached maximum iterations.")
    return "Analysis incomplete - reached maximum iterations."


# ============================================================
# STEP 5: Run the agent
# ============================================================

if __name__ == "__main__":
    
    # Create the sample database
    create_sample_database()
    
    # Example questions the agent can investigate autonomously
    questions = [
        """Investigate our business performance over the last 90 days. 
        I want to understand: Are we growing or shrinking? Is there anything 
        concerning in the data? Which channels are most efficient for 
        customer acquisition? Give me a report I can present to leadership.""",
    ]
    
    print("\n" + "="*70)
    print("  AGENTIC ANALYTICS WORKFLOW")
    print("  The agent will autonomously decide what to query,")
    print("  what to analyze, and what to report.")
    print("="*70)
    
    for question in questions:
        result = run_analytics_agent(question)
    
    print("\n\nOther questions you can ask this agent:")
    print("  - 'Why did churn spike in March? Root cause it.'")
    print("  - 'Which customer segment should we prioritize for retention?'")
    print("  - 'Compare channel efficiency and recommend budget reallocation.'")
    print("  - 'Is there a correlation between support ticket volume and churn?'")
