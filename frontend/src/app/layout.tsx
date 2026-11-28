import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MLTantra AI | Agentic ML Studio",
  description: "Explore data, compare machine learning models, and review validation evidence.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body className="antialiased">{children}</body>
    </html>
  );
}
