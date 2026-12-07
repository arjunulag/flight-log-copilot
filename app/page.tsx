"use client";

import { Chat } from "@/components/Chat";
import { Dashboard } from "@/components/Dashboard";
import { DashboardProvider } from "@/components/store";

export default function Page() {
  return (
    <DashboardProvider>
      <div className="grid h-screen grid-cols-[1fr_420px]">
        <main className="overflow-y-auto">
          <Dashboard />
        </main>
        <Chat />
      </div>
    </DashboardProvider>
  );
}
