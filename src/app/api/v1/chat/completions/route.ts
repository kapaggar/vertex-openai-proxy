import { handleChatCompletions, handleOptions } from "@/lib/proxy-handler";

export async function POST(request: Request): Promise<Response> {
  return handleChatCompletions(request);
}

export function OPTIONS(): Response {
  return handleOptions();
}
