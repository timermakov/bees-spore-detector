import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

type AppState = {
  projectId: number | null;
  setProjectId: (id: number | null) => void;
};

const AppContext = createContext<AppState | null>(null);

const STORAGE_KEY = "bees.selectedProjectId";

export function AppProvider({ children }: { children: ReactNode }) {
  const [projectId, setProjectId] = useState<number | null>(() => {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? Number(raw) : null;
  });

  useEffect(() => {
    if (projectId === null) {
      localStorage.removeItem(STORAGE_KEY);
    } else {
      localStorage.setItem(STORAGE_KEY, String(projectId));
    }
  }, [projectId]);

  return <AppContext.Provider value={{ projectId, setProjectId }}>{children}</AppContext.Provider>;
}

export function useApp(): AppState {
  const ctx = useContext(AppContext);
  if (!ctx) {
    throw new Error("useApp must be used inside AppProvider");
  }
  return ctx;
}
