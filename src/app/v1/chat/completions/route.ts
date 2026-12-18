import { handleChatCompletions } from "@/lib/proxy-handler";

export async function POST(request: Request): Promise<Response> {
  return handleChatCompletions(request);
}
