import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "ClaimGuard review queue",
  description: "Claims the ClaimGuard agent paused for an adjuster's review decision.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="topbar">
          <Link href="/" className="brand">
            ClaimGuard
          </Link>
          <span>Review queue for adjusters</span>
        </header>
        <main>{children}</main>
      </body>
    </html>
  );
}
