"""
app/ingestion/chunker.py
========================
Enterprise System Design: Recursive Character Text Splitter

WHY THIS FILE EXISTS:
  LLMs have token limits and lose focus on very long inputs ("Lost in the Middle").
  We break documents into small, overlapping chunks so only the RELEVANT chunk is
  retrieved and sent to the LLM — not the whole document.

DESIGN CHOICE — Recursive over Fixed-Size:
  Fixed-size cuts every N chars blindly (may cut mid-word/sentence).
  Recursive tries separators in order: paragraph → sentence → word → char.
  Result: chunks respect natural language boundaries — better embeddings,
  better retrieval quality.

OVERLAP DESIGN:
  Each chunk shares `chunk_overlap` characters with the next chunk.
  Prevents questions that span a boundary from missing context.
  Rule of thumb: overlap = 15–20% of chunk_size.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    """A single piece of a split document, ready for embedding and storage."""
    text: str           # The actual text content of this chunk
    index: int          # Position in the original document (0-based)
    start_char: int     # Character offset where this chunk starts in the original
    end_char: int       # Character offset where this chunk ends


class TextChunker:
    """
    Recursive Character Text Splitter.

    Splits text using a priority-ordered list of separators:
      1. Double newline  \\n\\n  → paragraph boundary (most meaningful split)
      2. Single newline  \\n     → line boundary
      3. Period+space    ". "   → sentence boundary
      4. Space           " "    → word boundary
      5. Empty string    ""     → character boundary (last resort)

    If a piece is still too large after splitting on separator[0],
    we recurse with separator[1], and so on — until all pieces fit.

    Args:
        chunk_size:    Max characters per chunk. Default 1000.
        chunk_overlap: Characters shared between adjacent chunks. Default 200.
        separators:    Override the separator hierarchy if needed.
    """

    # Production-proven separator hierarchy
    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: List[str] = None,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS

    def split(self, text: str) -> List[Chunk]:
        """
        Main public API. Splits raw text into overlapping Chunk objects.

        Returns list of Chunk dataclasses with text, index, start_char, end_char.
        Empty or whitespace-only text returns an empty list.
        """
        text = text.strip()
        if not text:
            return []

        # Step 1: Get raw text pieces via recursive splitting
        raw_pieces = self._recursive_split(text, self.separators)

        # Step 2: Merge small pieces and enforce chunk_size with overlap
        chunks = self._merge_with_overlap(raw_pieces, text)

        return chunks

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """
        Recursively splits text using the separator hierarchy.

        Algorithm:
          1. Try the first separator in the list.
          2. Split text on that separator.
          3. If a piece is still too large → recurse with the next separator.
          4. If no separator works → accept the piece as-is (atomic unit).
        """
        if not separators:
            # No more separators — return character-level pieces
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        separator = separators[0]
        remaining_separators = separators[1:]

        # Split on current separator; re-add separator to maintain context
        if separator == "":
            splits = list(text)
        else:
            raw_splits = text.split(separator)
            # Re-attach the separator to all but the last piece
            splits = []
            for i, piece in enumerate(raw_splits):
                if i < len(raw_splits) - 1:
                    splits.append(piece + separator)
                else:
                    splits.append(piece)

        # Remove empty strings
        splits = [s for s in splits if s.strip()]

        # For each piece, recurse if it's still too large
        final_pieces = []
        for piece in splits:
            if len(piece) > self.chunk_size:
                # This piece is too large — go deeper in the separator hierarchy
                final_pieces.extend(self._recursive_split(piece, remaining_separators))
            else:
                final_pieces.append(piece)

        return final_pieces

    def _merge_with_overlap(self, pieces: List[str], original_text: str) -> List[Chunk]:
        """
        Merges small pieces into chunks of up to chunk_size characters,
        then adds overlap by pulling characters from the previous chunk's tail.

        Tracks character offsets in the original text for downstream use
        (e.g. highlighting the source passage in a UI).
        """
        chunks: List[Chunk] = []
        current_text = ""
        chunk_index = 0

        for piece in pieces:
            # If adding this piece would exceed chunk_size, flush current chunk
            if current_text and len(current_text) + len(piece) > self.chunk_size:
                chunk_text = current_text.strip()
                if chunk_text:
                    start = original_text.find(chunk_text)
                    chunks.append(Chunk(
                        text=chunk_text,
                        index=chunk_index,
                        start_char=max(0, start),
                        end_char=max(0, start) + len(chunk_text),
                    ))
                    chunk_index += 1

                # Carry over the tail for overlap
                overlap_text = current_text[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                current_text = overlap_text + piece
            else:
                current_text += piece

        # Flush the final remaining piece
        if current_text.strip():
            chunk_text = current_text.strip()
            start = original_text.find(chunk_text)
            chunks.append(Chunk(
                text=chunk_text,
                index=chunk_index,
                start_char=max(0, start),
                end_char=max(0, start) + len(chunk_text),
            ))

        return chunks
