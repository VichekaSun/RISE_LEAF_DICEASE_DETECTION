from .database import get_connection

def save_prediction(label: str, confidence: float, created_at):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO predictions (predicted_label, confidence, created_at)
        VALUES (%s, %s, %s)
        """,
        (label, confidence, created_at)
    )

    conn.commit()
    cur.close()
    conn.close()
