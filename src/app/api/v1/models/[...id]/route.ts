import { handleGetModel, handleOptions } from "@/lib/proxy-handler";

export async function GET(
  request: Request,
  context: { params: Promise<{ id: string[] }> }
): Promise<Response> {
  const { id } = await context.params;
  const modelId = id.join("/");
  return handleGetModel(request, modelId);
}

export function OPTIONS(): Response {
  return handleOptions();
}
