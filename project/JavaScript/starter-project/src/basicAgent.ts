import "dotenv/config";
import { OrchestrationClient } from "@sap-ai-sdk/orchestration";
import type { AgentStateType } from "./types.js";
import { StateGraph, END, START } from "@langchain/langgraph";
import { AgentState } from "./types.js";
import { callRPT1Tool } from "./tools.js";
import { payload } from "./payload.js";

const orchestrationClient = new OrchestrationClient(
  {
    promptTemplating: {
      model: {
        name: process.env.MODEL_NAME!,
        params: {
          temperature: 0.7,
          max_tokens: 1000,
        },
      },
    },
  },
  { resourceGroup: "ai-agents-codejam" },
);

async function appraiserNode(
  state: AgentStateType,
): Promise<Partial<AgentStateType>> {
  console.log("\n🔍 Appraiser Agent starting...");

  const result = await callRPT1Tool(payload);

  const appraisalResult = `Insurance Appraisal Complete: ${result}
  Summary: Successfully predicted missing insurance values and item categories for the stolen artworks.`;
  console.log("✅ Appraisal complete");

  return {
    appraisal_result: appraisalResult,
    messages: [
      ...state.messages,
      { role: "assistant", content: appraisalResult },
    ],
  };
}

function buildGraph() {
  const workflow = new StateGraph(AgentState);

  workflow
    .addNode("appraiser", appraiserNode)
    .addEdge(START, "appraiser")
    .addEdge("appraiser", END);

  return workflow.compile();
}

async function main() {
  const app = buildGraph();

  const result = await app.invoke({
    suspect_names: "Sophie Dubois, Marcus Chen, Viktor Petrov",
    messages: [],
  });

  console.log("\n" + "=".repeat(50));
  console.log("Insurance Appraiser Report:");
  console.log("=".repeat(50));
  console.log(result.appraisal_result);
}

main();
