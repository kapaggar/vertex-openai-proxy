import { connection } from "next/server";
import { getProxyHealthStatus } from "@/lib/config";

export async function GET(): Promise<Response> {
  await connection();
  const health = getProxyHealthStatus();
  return new Response(JSON.stringify(health), {
    status: 200,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}
