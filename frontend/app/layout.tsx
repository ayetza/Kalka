// Layout raíz: metadatos, fuentes y el CSS global. Cada página llega en `children`.
import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Kalka",
  description: "Check whether a text copies another one, and see where it comes from.",
};

// Envuelve todas las rutas. Figtree es la sans; Newsreader, la serif.
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap"
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
