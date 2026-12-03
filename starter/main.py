"""
Customer Support AI Agent — Starter Code
==========================================
Your task is to complete this file by implementing all sections marked
with # TODO comments.

Reference the project instructions and rubric for guidance.
Work through each section yourself.

Run locally (after filling in config values):
  uv run main.py '{"prompt": "Hello", "customer_id": "CUST-123", "session_id": "s1"}'

Deploy to AgentCore:
  agentcore deploy

Invoke deployed agent:
  agentcore invoke '{"prompt": "Hello", "customer_id": "CUST-123", "session_id": "s1"}'
"""

# ── Imports ───────────────────────────────────────────────────────────────────
# These imports are provided. Do not remove them.
from strands_tools.browser import AgentCoreBrowser
from strands import Agent, tool
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from bedrock_agentcore.memory import MemoryClient
from strands.models import BedrockModel
from strands.tools.mcp.mcp_client import MCPClient
from mcp.client.streamable_http import streamable_http_client
import argparse, json
import os, asyncio, boto3
from strands.hooks import (
    HookProvider, AfterInvocationEvent, HookRegistry, MessageAddedEvent,
)
import logging
import uuid
from typing import Dict
from bedrock_agentcore.tools.code_interpreter_client import code_session
from strands_tools.browser import AgentCoreBrowser


logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("CSAI_Agent")

# ── TODO 1 — App Initialisation ───────────────────────────────────────────────
# Create a BedrockAgentCoreApp instance.
# This registers the ASGI server for AgentCore deployment.
# There must be exactly one instance per deployment.
#
# Hint: app = BedrockAgentCoreApp()

# TODO: Create the BedrockAgentCoreApp instance
app = BedrockAgentCoreApp()  # Replace this line


# Suppress interactive tool-consent prompts (required in headless deployments).
os.environ["BYPASS_TOOL_CONSENT"] = "true"


# ── TODO 2 — Configuration ────────────────────────────────────────────────────
# Replace the placeholder strings with your actual AWS resource values.
# You collected these in the infrastructure setup section of the project instructions.
#
# GATEWAY_URL format: https://<alias>.gateway.bedrock-agentcore.<region>.amazonaws.com/mcp
# This starter uses an unsigned MCP connection and therefore assumes the
# project Gateway is configured with the NONE authorizer.
# KB_ID       format: 10-character alphanumeric string from the KB console
# REGION:     your AWS region, e.g. "us-east-1"
# MEMORY_ID   format: shown in the AgentCore Memory console

GATEWAY_URL = "https://customersupportgateway-e8smyq7nvy.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"  # TODO: Replace with your Gateway URL
KB_ID = "NKJJWC7FQX"          # TODO: Replace with your Knowledge Base ID
REGION      = "us-east-1"        # TODO: Replace with your AWS region
MEMORY_ID = "CustomerSupportMemory-RWo9mtDRIH"       # TODO: Replace with your Memory ID


# ── TODO 3 — Model and Clients ────────────────────────────────────────────────
# Create:
#   1. A BedrockModel using model_id "global.amazon.nova-2-lite-v1:0"
#   2. A MemoryClient with region_name=REGION
#   3. A boto3 client for the "bedrock-agent-runtime" service in REGION
#
# Hint: model = BedrockModel(model_id=model_id)

model_id = "global.amazon.nova-2-lite-v1:0"

# TODO: Create the BedrockModel instance
model = BedrockModel(model_id=model_id) 

# TODO: Create the MemoryClient instance
memory_client = MemoryClient(region_name=REGION)

# TODO: Create the boto3 bedrock-agent-runtime client
_bedrock_runtime = boto3.client(
    "bedrock-agent-runtime",
    region_name=REGION
)


# ── TODO 4 — Namespace Helper ─────────────────────────────────────────────────
# Implement get_namespaces() to return a dict mapping strategy type to
# namespace template string.
#
# Steps:
#   1. Call mem_client.get_memory_strategies(memory_id) to get strategy list
#   2. Read the namespace from strategy["namespaceTemplates"][0].
#      For compatibility with older AgentCore responses, fall back to
#      strategy["namespaces"][0] when namespaceTemplates is absent.
#
# Example output:
#   { "SEMANTIC": "cs_agent/{actorId}/facts",
#     "USER_PREFERENCE": "cs_agent/{actorId}/preferences" }

def get_namespaces(mem_client, memory_id):
    """Get namespace templates for each memory strategy."""

    strategies = mem_client.get_memory_strategies(memory_id)

    namespaces = {}

    for strategy in strategies:
        strategy_type = strategy.get(
            "memoryStrategyType",
            strategy.get("type")
        )

        templates = (
            strategy.get("namespaceTemplates")
            or strategy.get("namespaces")
            or []
        )

        if strategy_type and templates:
            namespaces[strategy_type] = templates[0]

    return namespaces


# ── TODO 5 — Memory Hook ──────────────────────────────────────────────────────
# Implement MemoryHook, a HookProvider subclass that adds long-term memory.
#
# The class needs:
#   __init__(self, actor_id, session_id, memory_client, memory_id)
#     — store all four as instance attributes
#     — call get_namespaces() and store the result as self.namespaces
#
#   retrieve_customer_context(self, event: MessageAddedEvent)
#     — only runs for plain-text user messages (not tool results)
#     — for each strategy namespace, call memory_client.retrieve_memories(
#          memory_id, namespace (formatted with actorId), query, top_k=5)
#     — collect non-empty memory texts tagged with their strategy type
#     — if any memories found, prepend them to the user message as:
#          "Customer Context:\n<memories>\n\n<original_message>"
#
#   save_support_interaction(self, event: AfterInvocationEvent)
#     — walk the message list backwards to find the last plain-text user
#       query and the last assistant response
#     — call memory_client.create_event(memory_id, actor_id, session_id,
#          messages=[(customer_query, "USER"), (agent_response, "ASSISTANT")])
#
#   register_hooks(self, registry: HookRegistry)
#     — register retrieve_customer_context on MessageAddedEvent
#     — register save_support_interaction on AfterInvocationEvent

class MemoryHook(HookProvider):
    """Long-term memory hook for the customer support agent."""

    def __init__(
        self,
        actor_id: str,
        session_id: str,
        memory_client: MemoryClient,
        memory_id: str,
    ):
        self.actor_id = actor_id
        self.session_id = session_id
        self.memory_client = memory_client
        self.memory_id = memory_id

        self.namespaces = get_namespaces(memory_client, memory_id)

    @staticmethod
    def _get_plain_text(message):
        """Extract text only from a plain-text message."""

        if not isinstance(message, dict):
            return ""

        content = message.get("content", [])

        if isinstance(content, str):
            return content

        if not isinstance(content, list):
            return ""

        # Ignore messages containing tool calls or tool results.
        if any(
            isinstance(block, dict)
            and ("toolUse" in block or "toolResult" in block)
            for block in content
        ):
            return ""

        text_parts = [
            block["text"]
            for block in content
            if isinstance(block, dict)
            and isinstance(block.get("text"), str)
        ]

        return "\n".join(text_parts).strip()

    def retrieve_customer_context(self, event: MessageAddedEvent):
        """Retrieve relevant customer memories and prepend them to the message."""

        message = event.message

        if message.get("role") != "user":
            return

        original_message = self._get_plain_text(message)

        if not original_message:
            return

        collected_memories = []

        for strategy_type, namespace_template in self.namespaces.items():
            namespace = namespace_template.format(
                actorId=self.actor_id
            )

            try:
                memories = self.memory_client.retrieve_memories(
                    self.memory_id,
                    namespace,
                    original_message,
                    top_k=5,
                )

                for memory in memories:
                    memory_text = (
                        memory.get("content", {}).get("text", "")
                        if isinstance(memory.get("content"), dict)
                        else ""
                    )

                    if memory_text:
                        collected_memories.append(
                            f"[{strategy_type}] {memory_text}"
                        )

            except Exception as error:
                logging.warning(
                    "Memory retrieval failed for %s: %s",
                    strategy_type,
                    error,
                )

        if collected_memories:
            context = "\n".join(collected_memories)

            message["content"] = [{
                "text": (
                    f"Customer Context:\n{context}\n\n"
                    f"{original_message}"
                )
            }]

    def save_support_interaction(self, event: AfterInvocationEvent):
        """Save the latest customer query and assistant response."""

        messages = event.agent.messages

        customer_query = ""
        agent_response = ""

        for message in reversed(messages):
            role = message.get("role")

            if role == "assistant" and not agent_response:
                agent_response = self._get_plain_text(message)

            elif role == "user" and not customer_query:
                customer_query = self._get_plain_text(message)

            if customer_query and agent_response:
                break

        if not customer_query or not agent_response:
            logging.warning(
                "Could not find both a customer query and assistant response."
            )
            return

        try:
            self.memory_client.create_event(
                self.memory_id,
                self.actor_id,
                self.session_id,
                messages=[
                    (customer_query, "USER"),
                    (agent_response, "ASSISTANT"),
                ],
            )

        except Exception as error:
            logging.warning(
                "Failed to save support interaction: %s",
                error,
            )

    def register_hooks(self, registry: HookRegistry):
        """Register the memory callbacks."""

        registry.add_callback(
            MessageAddedEvent,
            self.retrieve_customer_context,
        )

        registry.add_callback(
            AfterInvocationEvent,
            self.save_support_interaction,
        )

# ── TODO 6 — Knowledge Base Tool ─────────────────────────────────────────────
# Implement search_knowledge_base(query) using the @tool decorator.
#
# Steps:
#   1. Guard: if KB_ID is empty return "Knowledge base not configured."
#   2. Call _bedrock_runtime.retrieve(
#          knowledgeBaseId=KB_ID,
#          retrievalQuery={"text": query}
#      )
#   3. Extract resp["retrievalResults"]; return a message if empty
#   4. Join the text chunks with "\n---\n" and return the result
#
# The docstring is the tool description — the model uses it to decide when
# to call this tool, so keep it clear and accurate.

@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the Amazon product catalog and support knowledge base.
    Use this for product specifications, return policies, warranty
    information, loyalty program details, and order status definitions.

    Args:
        query: The question or topic to search for

    Returns:
        Relevant information retrieved from the knowledge base
    """
    if not KB_ID or KB_ID == "<kbid>":
        return "Knowledge Base is not configured yet."

    try:
        response = _bedrock_runtime.retrieve(
            knowledgeBaseId=KB_ID,
            retrievalQuery={"text": query},
        )

        results = response.get("retrievalResults", [])

        if not results:
            return "No relevant information found in the Knowledge Base."

        chunks = []

        for result in results:
            content = result.get("content", {})
            text = content.get("text", "")

            if text:
                chunks.append(text)

        if not chunks:
            return "No readable information found in the Knowledge Base."

        return "\n---\n".join(chunks)

    except Exception as error:
        logging.exception("Knowledge Base retrieval failed")
        return f"Knowledge Base search failed: {error}"

# ── TODO 7 — Loyalty Discount Tool (Code Interpreter) ────────────────────────
# Implement calculate_loyalty_discount() using the @tool decorator.
#
# The tool must:
#   1. Build a self-contained Python code string that:
#        • Defines earn_rates: {"standard": 1, "device": 2, "fresh": 5}
#        • Defines tier_rates: {"Silver": 0.00, "Gold": 0.10, "Platinum": 0.15}
#        • Calculates points_redeemed (floor to nearest 500, cap at 50% of order)
#        • Calculates tier_discount (applied to subtotal after points)
#        • Calculates final_total, total_savings, points_earned, remaining_points
#        • Prints a JSON result dict
#   2. Execute the code with code_session(REGION).invoke("executeCode", {...})
#      using language="python" and clearContext=True
#   3. Return the first result event as a JSON string
#   4. Include a fallback that computes only the tier discount if the
#      Code Interpreter is unavailable


@tool
def calculate_loyalty_discount(
    loyalty_points: int,
    tier: str,
    order_total: float,
    product_category: str = "standard",
) -> str:
    """
    Calculate the loyalty discount for a customer order using the
    AgentCore Code Interpreter. Runs exact arithmetic in a secure sandbox.

    Args:
        loyalty_points:   Customer's current points balance
        tier:             Customer tier — Silver, Gold, or Platinum
        order_total:      Order total in USD
        product_category: standard, device, or fresh

    Returns:
        Full discount breakdown and final price
    """

    # Build a self-contained Python script for Code Interpreter.
    code = f"""
import json

loyalty_points = {max(0, int(loyalty_points))}
tier = {json.dumps(tier)}
order_total = round(max(0.0, float({float(order_total)})), 2)
product_category = {json.dumps(product_category)}

earn_rates = dict(standard=1, device=2, fresh=5)
tier_rates = dict(Silver=0.00, Gold=0.10, Platinum=0.15)

POINTS_PER_DOLLAR = 100

# Redeem points in multiples of 500, capped at 50% of the order.
points_from_balance = (loyalty_points // 500) * 500
max_points_for_order = int(
    (order_total * 0.50 * POINTS_PER_DOLLAR) // 500
) * 500

points_redeemed = min(points_from_balance, max_points_for_order)
points_value = points_redeemed / POINTS_PER_DOLLAR

# Apply the tier discount after deducting redeemed points.
subtotal_after_points = round(max(0, order_total - points_value), 2)
tier_discount = round(
    subtotal_after_points * tier_rates.get(tier, 0.0), 2
)

final_total = round(max(0, subtotal_after_points - tier_discount), 2)
total_savings = round(order_total - final_total, 2)

points_earned = int(
    final_total * earn_rates.get(product_category, 1)
)
remaining_points = loyalty_points - points_redeemed + points_earned

result = dict(
    points_redeemed=points_redeemed,
    points_value=round(points_value, 2),
    tier_discount_pct=tier_rates.get(tier, 0.0) * 100,
    tier_discount=round(tier_discount, 2),
    final_total=final_total,
    total_savings=total_savings,
    points_earned=points_earned,
    remaining_points=remaining_points
)

print(json.dumps(result))
"""

    try:
        # Start a Code Interpreter session and execute the calculation.
        with code_session(REGION) as code_client:
            response = code_client.invoke(
                "executeCode",
                {
                    "code": code,
                    "language": "python",
                    "clearContext": True,
                },
            )

            # Return the first result event as JSON.
            for event in response.get("stream", []):
                if "result" in event:
                    return json.dumps(event["result"])

            return json.dumps({"error": "No result returned by Code Interpreter."})

    except Exception as e:
        logging.warning("Code Interpreter unavailable: %s", e)

        # Fallback: calculate the tier discount only.
        tier_rates = {
            "Silver": 0.00,
            "Gold": 0.10,
            "Platinum": 0.15,
        }

        discount_rate = tier_rates.get(tier, 0.0)
        tier_discount = round(max(0.0, order_total) * discount_rate, 2)
        final_total = round(max(0.0, order_total - tier_discount), 2)

        return json.dumps({
            "fallback": True,
            "points_redeemed": 0,
            "tier_discount_pct": discount_rate * 100,
            "tier_discount": tier_discount,
            "final_total": final_total,
            "total_savings": tier_discount,
            "points_earned": 0,
            "remaining_points": max(0, loyalty_points),
        })


system_prompt = """
You are a helpful, accurate AI customer support agent for a fictional
Amazon store.

Your responsibilities:

1. PRODUCT AND POLICY QUESTIONS
- Use search_knowledge_base for product specifications, warranties,
  return policies, refunds, loyalty rewards, and order status definitions.
- Base answers on retrieved information. Do not invent product details
  or policies.

2. ORDER TRACKING
- Use the appropriate Gateway tools to retrieve order and customer
  information.
- Ask for an order ID or customer ID if required information is missing.
- Report the returned status, tracking details, carrier, and estimated
  delivery accurately.

3. RETURNS AND REFUNDS
- Use the Gateway refund tools to initiate refunds, check refund status,
  and generate return labels.
- Confirm the relevant order details before initiating a refund.
- Never claim a refund was processed unless the tool confirms it.

4. CUSTOMER MEMORY
- Use available customer context to remember names, preferences,
  and relevant support history.
- Respect the customer's communication preferences.
- Never invent remembered information.

5. LOYALTY REWARDS
- Use calculate_loyalty_discount for exact discount calculations.
- Explain points redeemed, tier discount, final total, and remaining
  points using the tool's returned results.
- Do not calculate a different result independently.

6. LIVE WEB INFORMATION
- Use the browser tool when the customer requests current information
  from a website.
- Clearly distinguish live website information from store policies.

GENERAL RULES
- Be polite, concise, and professional.
- Ask clarifying questions when essential details are missing.
- Never fabricate order details, refund confirmations, or customer data.
- Explain when a tool cannot complete an operation.
- Protect customer information and avoid requesting unnecessary
  sensitive details.
"""


# ── TODO 8 — Agent Entrypoint ─────────────────────────────────────────────────
# Implement the invoke() function decorated with @app.entrypoint.
#
# Steps:
#   1. Extract user_input, actor_id, and session_id from the payload
#      (generate a UUID if session_id is missing)
#   2. Instantiate MemoryHook for this actor/session
#   3. Instantiate AgentCoreBrowser(region=REGION)
#   4. Build the tools list: [search_knowledge_base, calculate_loyalty_discount,
#                              agent_core_browser.browser]
#   5. Connect to the Gateway via MCPClient, load gateway_tools, extend tools list
#   6. Create and invoke the Agent with all tools, hooks, and system_prompt
#   7. Return the text from the first content block of the response
#   8. Handle exceptions gracefully


@app.entrypoint
async def invoke(payload, context=None):
    """
    Main handler called by AgentCore for every incoming request.
    """
    try:
        # 1. Extract request details
        user_input = payload.get("prompt", "").strip()
        actor_id = str(payload.get("customer_id") or "anonymous")
        session_id = payload.get("session_id") or str(uuid.uuid4())

        if not user_input:
            return "Please provide a customer support question."

        # 2. Initialise the customer's memory hook
        memory_hook = MemoryHook(
            actor_id=actor_id,
            session_id=session_id,
            memory_client=memory_client,
            memory_id=MEMORY_ID,
        )

        # 3. Initialise the AgentCore browser
        agent_core_browser = AgentCoreBrowser(region=REGION)

        # 4. Add our local tools
        tools = [
            search_knowledge_base,
            calculate_loyalty_discount,
            agent_core_browser.browser,
        ]

        # 5. Connect to the Gateway and load its tools
        if not GATEWAY_URL or GATEWAY_URL == "<gateway_url>":
            raise ValueError("Gateway URL has not been configured.")

        mcp_client = MCPClient(
            lambda: streamable_http_client(GATEWAY_URL)
        )

        with mcp_client:
            gateway_tools = mcp_client.list_tools_sync()
            tools.extend(gateway_tools)

            logging.info(
                "Loaded %d Gateway tools: %s",
                len(gateway_tools),
                [tool.tool_name for tool in gateway_tools],
            )

            # 6. Create and invoke the agent
            agent = Agent(
                model=model,
                tools=tools,
                hooks=[memory_hook],
                system_prompt=system_prompt,
            )

            response = agent(user_input)

        # 7. Extract the first text response
        content = response.message.get("content", [])

        if content and isinstance(content[0], dict):
            return content[0].get("text", str(response))

        return str(response)

    except Exception as error:
        logging.exception("Agent invocation failed")
        return f"I'm sorry, I couldn't process your request. Error: {error}"


# ── CLI entry point (do not modify) ──────────────────────────────────────────
def main():
    """Run one invocation from the command line for local testing."""
    parser = argparse.ArgumentParser()
    parser.add_argument("payload", type=str)
    args = parser.parse_args()
    response = asyncio.run(invoke(json.loads(args.payload)))
    print(response)


if __name__ == "__main__":
    app.run()
    # Uncomment the line below and comment app.run() for local CLI testing:
    # main()
