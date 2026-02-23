"""
Entity Extraction
Gen AI Engineer owns: Extract important facts from conversations
"""
import psycopg
from typing import List, Dict, Any
from datetime import datetime
import json
from config.settings import settings
from llm.client import LLMClient


def get_db_connection():
    """Get database connection."""
    return psycopg.connect(settings.database_url)


class EntityExtractor:
    """
    Extract and track entities (facts) from conversations.
    YOU decide what entities to extract!
    """

    def __init__(self):
        self.llm_client = LLMClient()

    def extract_entities(
        self,
        user_message: str,
        assistant_message: str
    ) -> List[Dict[str, Any]]:
        """
        Extract entities from a conversation exchange.

        Args:
            user_message: User's message
            assistant_message: Assistant's response

        Returns:
            List of extracted entities
        """
        prompt = f"""Extract important personal facts from this conversation.

User: {user_message}
Assistant: {assistant_message}

Extract facts in JSON format:
{{
    "entities": [
        {{
            "type": "preference|personal|work|location|interest",
            "name": "short descriptor",
            "value": "the actual fact",
            "confidence": 0.0-1.0
        }}
    ]
}}

Examples:
- User says "I'm a teacher" → {{"type": "work", "name": "occupation", "value": "teacher", "confidence": 0.9}}
- User says "I love pizza" → {{"type": "preference", "name": "favorite_food", "value": "pizza", "confidence": 0.8}}
- User says "I live in Boston" → {{"type": "location", "name": "city", "value": "Boston", "confidence": 0.9}}

Only extract clear, factual information. Return empty array if no entities found.
"""

        try:
            response = self.llm_client.generate(
                prompt=prompt,
                temperature=0.1,  # Very low for factual extraction
                max_tokens=300
            )

            # Clean response - remove markdown code blocks if present
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```")[1]
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:]
                cleaned = cleaned.strip()

            result = json.loads(cleaned)

            # Handle both {"entities": [...]} and direct [...] formats
            if isinstance(result, list):
                return result
            elif isinstance(result, dict):
                return result.get('entities', [])
            else:
                return []

        except json.JSONDecodeError:
            # LLM didn't return valid JSON, skip entity extraction
            return []
        except Exception as e:
            print(f"Error extracting entities: {e}")
            return []

    def save_entity(
        self,
        user_id: str,
        entity_type: str,
        entity_name: str,
        entity_value: str,
        confidence: float,
        source_message_id: int = None
    ) -> int:
        """
        Save extracted entity to database.

        Args:
            user_id: User identifier
            entity_type: Type of entity (preference, personal, etc.)
            entity_name: Entity name (occupation, favorite_food, etc.)
            entity_value: Entity value (teacher, pizza, etc.)
            confidence: Confidence score (0.0-1.0)
            source_message_id: Message this came from

        Returns:
            Entity ID
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            # Check if entity exists, update or insert
            cursor.execute("""
                INSERT INTO extracted_entities
                (user_id, entity_type, entity_name, entity_value,
                 confidence, source_message_id, first_mentioned, last_mentioned)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id, entity_name)
                DO UPDATE SET
                    entity_value = EXCLUDED.entity_value,
                    confidence = GREATEST(extracted_entities.confidence, EXCLUDED.confidence),
                    last_mentioned = EXCLUDED.last_mentioned,
                    mention_count = extracted_entities.mention_count + 1
                RETURNING id
            """, (
                user_id,
                entity_type,
                entity_name,
                entity_value,
                confidence,
                source_message_id,
                datetime.now(),
                datetime.now()
            ))

            entity_id = cursor.fetchone()[0]
            conn.commit()

            return entity_id

        except Exception as e:
            conn.rollback()
            print(f"Error saving entity: {e}")
            raise
        finally:
            cursor.close()
            conn.close()

    def get_user_entities(
        self,
        user_id: str,
        entity_type: str = None
    ) -> List[Dict[str, Any]]:
        """
        Get all entities for a user.

        Args:
            user_id: User identifier
            entity_type: Optional filter by type

        Returns:
            List of entities
        """
        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            if entity_type:
                cursor.execute("""
                    SELECT
                        entity_type,
                        entity_name,
                        entity_value,
                        confidence,
                        mention_count,
                        last_mentioned
                    FROM extracted_entities
                    WHERE user_id = %s AND entity_type = %s
                    ORDER BY confidence DESC, mention_count DESC
                """, (user_id, entity_type))
            else:
                cursor.execute("""
                    SELECT
                        entity_type,
                        entity_name,
                        entity_value,
                        confidence,
                        mention_count,
                        last_mentioned
                    FROM extracted_entities
                    WHERE user_id = %s
                    ORDER BY confidence DESC, mention_count DESC
                """, (user_id,))

            entities = []
            for row in cursor.fetchall():
                entities.append({
                    'type': row[0],
                    'name': row[1],
                    'value': row[2],
                    'confidence': float(row[3]),
                    'mention_count': row[4],
                    'last_mentioned': row[5]
                })

            return entities

        finally:
            cursor.close()
            conn.close()

    def get_entity_context(
        self,
        user_id: str
    ) -> str:
        """
        Format user entities for LLM context.

        Args:
            user_id: User identifier

        Returns:
            Formatted string of user facts
        """
        entities = self.get_user_entities(user_id)

        if not entities:
            return ""

        lines = ["=== Known Facts About User ==="]

        # Group by type
        by_type = {}
        for entity in entities:
            entity_type = entity['type']
            if entity_type not in by_type:
                by_type[entity_type] = []
            by_type[entity_type].append(entity)

        # Format by type
        for entity_type, items in by_type.items():
            lines.append(f"\n{entity_type.title()}:")
            for item in items:
                lines.append(f"  - {item['name']}: {item['value']}")

        return "\n".join(lines)

    def process_conversation_exchange(
        self,
        user_id: str,
        user_message: str,
        assistant_message: str,
        user_message_id: int
    ) -> int:
        """
        Extract and save entities from a conversation exchange.
        Call this after each assistant response!

        Args:
            user_id: User identifier
            user_message: User's message
            assistant_message: Assistant's response
            user_message_id: Message ID (for tracking source)

        Returns:
            Number of entities extracted
        """
        entities = self.extract_entities(user_message, assistant_message)

        saved_count = 0
        for entity in entities:
            try:
                self.save_entity(
                    user_id=user_id,
                    entity_type=entity['type'],
                    entity_name=entity['name'],
                    entity_value=entity['value'],
                    confidence=entity['confidence'],
                    source_message_id=user_message_id
                )
                saved_count += 1
            except Exception as e:
                print(f"Error saving entity: {e}")
                continue

        return saved_count


# Global instance
entity_extractor = EntityExtractor()
