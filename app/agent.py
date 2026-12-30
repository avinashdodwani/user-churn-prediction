import os
import json
import pickle
import pandas as pd
from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

# ---------------------------------------------------------
# 1. Load the saved ML model and encoders
# ---------------------------------------------------------
with open("notebooks/customer_churn_model.pkl", "rb") as f:
    model_data = pickle.load(f)
model = model_data["model"]

with open("notebooks/encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

# ---------------------------------------------------------
# 2. Define Real Action Tools (The "Autonomous" Layer)
# ---------------------------------------------------------
@tool
def get_recommended_plan(contract: str, monthly_charges: float, tenure: int) -> str:
    """Calculates the best retention offer based on the customer's contract and tenure."""
    if contract == "Month-to-month" and tenure < 12:
        new_price = round(monthly_charges * 0.85, 2)
        return f"Offer 15% discount (${new_price}/mo) to upgrade to a 1-Year Contract."
    elif monthly_charges > 70:
        return "Offer free TechSupport + OnlineSecurity add-on bundle for 6 months."
    else:
        return "Offer a 10% loyalty credit for the next 3 billing cycles."

@tool
def draft_retention_email(customer_name: str, offer: str, churn_prob: float) -> str:
    """Drafts and saves a personalized retention email to outbox/."""
    os.makedirs("outbox", exist_ok=True)
    email_body = f"""Subject: A special thank-you offer for you, {customer_name}

Hi {customer_name},

We noticed you've been with us and want to make sure you're getting the best value.
As a valued customer, we'd love to offer you: {offer}

Reply to this email or click in your dashboard to activate this today!

Best regards,
Customer Success Team
"""
    filename = f"outbox/{customer_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(filename, "w") as f:
        f.write(email_body)
    return f"Retention email drafted and saved to {filename} (Risk: {churn_prob:.1%})."

@tool
def create_retention_ticket(customer_id: str, risk_level: str, action_taken: str) -> str:
    """Logs an automated support ticket into retention_tickets.json for the CRM team."""
    ticket = {
        "ticket_id": f"TKT-{datetime.now().strftime('%H%M%S')}",
        "customer_id": customer_id,
        "risk_level": risk_level,
        "action_taken": action_taken,
        "timestamp": datetime.now().isoformat()
    }
    log_file = "retention_tickets.json"
    tickets = []
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            tickets = json.load(f)
    tickets.append(ticket)
    with open(log_file, "w") as f:
        json.dump(tickets, f, indent=2)
    return f"Ticket {ticket['ticket_id']} created in {log_file}."

# ---------------------------------------------------------
# 3. Connect Gemini with Tool Calling
# ---------------------------------------------------------
tools = [get_recommended_plan, draft_retention_email, create_retention_ticket]
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0,
    transport="rest",
    request_timeout=20,
).bind_tools(tools)

def run_churn_agent(customer_id: str, customer_name: str, input_data: dict):
    # Step A: ML Prediction
    df = pd.DataFrame([input_data])
    for col, encoder in encoders.items():
        df[col] = encoder.transform(df[col])

    churn_prob = float(model.predict_proba(df)[0][1])

    print(f"\n[ML Model] Customer {customer_id} -> Churn Prob: {churn_prob:.1%}")

    if churn_prob < 0.50:
        print("[Agent] Low churn risk. No retention action needed.")
        return

    # Step B: Autonomous Agent Execution
    prompt = f"""
    A telecom customer has been flagged as HIGH CHURN RISK by our ML model.
    - Customer ID: {customer_id}
    - Name: {customer_name}
    - Churn Probability: {churn_prob:.1%}
    - Profile: {json.dumps(input_data)}

    Execute the full retention workflow using your tools:
    1. Call get_recommended_plan to determine the best retention offer.
    2. Call draft_retention_email with the recommended offer.
    3. Call create_retention_ticket to log the action for the retention team.
    """
    messages = [HumanMessage(content=prompt)]

    # Tool-calling loop
    while True:
        ai_msg = llm.invoke(messages)
        messages.append(ai_msg)
        if not ai_msg.tool_calls:
            print("\n[Agent Final Report]\n", ai_msg.content)
            break
        for tc in ai_msg.tool_calls:
            print(f"[Agent Action] Calling tool: {tc['name']} with {tc['args']}")
            selected_tool = {t.name: t for t in tools}[tc["name"]]
            tool_result = selected_tool.invoke(tc["args"])
            print(f"  -> Result: {tool_result}")
            messages.append({
                "role": "tool",
                "content": str(tool_result),
                "tool_call_id": tc["id"]
            })

# ---------------------------------------------------------
# 4. Test Run (High-Risk Customer)
# ---------------------------------------------------------
if __name__ == "__main__":
    high_risk_customer = {
        'gender': 'Male', 'SeniorCitizen': 1, 'Partner': 'No', 'Dependents': 'No',
        'tenure': 1, 'PhoneService': 'Yes', 'MultipleLines': 'Yes',
        'InternetService': 'Fiber optic', 'OnlineSecurity': 'No', 'OnlineBackup': 'No',
        'DeviceProtection': 'No', 'TechSupport': 'No', 'StreamingTV': 'Yes',
        'StreamingMovies': 'Yes', 'Contract': 'Month-to-month', 'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check', 'MonthlyCharges': 99.65, 'TotalCharges': 99.65
    }
    run_churn_agent("9237-HQITU", "Rahul Verma", high_risk_customer)