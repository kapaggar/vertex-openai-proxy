import { handleListModels } from "@/lib/proxy-handler";

export async function GET(request: Request): Promise<Response> {
  return handleListModels(request);
}
