import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Sophie — robot brain",
  description: "Speak with the artificial robot brain through Mazed Percept-1.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="dark h-full antialiased">
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
