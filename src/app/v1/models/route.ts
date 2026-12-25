import { handleListModels, handleOptions } from "@/lib/proxy-handler";

export async function GET(request: Request): Promise<Response> {
  return handleListModels(request);
}

export function OPTIONS(): Response {
  return handleOptions();
}
