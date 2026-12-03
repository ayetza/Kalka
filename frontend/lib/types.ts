// Lo que devuelven /api/search y /api/compare.
// Span es [inicio, fin) en caracteres de la oración.
export type Span = [number, number];

export type Match = {
  sentence: string;       // oración del texto enviado
  source: string;         // oración de la fuente
  source_label?: string;  // nombre de la fuente
  probability: number;    // 0..1, probabilidad de copia
  spans: Span[];          // fragmentos copiados en sentence
  source_spans: Span[];   // los mismos, en source
};

export type Result = {
  probability: number;    // probabilidad global
  total_sentences: number;
  matches: Match[];
  elapsed_ms: number;     // lo añade el cliente; la API manda server_ms
};
