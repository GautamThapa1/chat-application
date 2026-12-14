"""Turning task reminders on and off over real gRPC."""

from backend.chat import db
from backend.chat.test_chat_stream_integration import _Client, grpc_runtime  # noqa: F401
from backend.generated import chat_pb2

ENDPOINT = "https://fcm.googleapis.com/fcm/send/abc123"
P256DH = ("BNcRdreALRFXTkOOUHK1EtK2wtaz5Ry4YfYCA_0QTpQtUbVlUls0VJXg7A8u-Ts1Xbjha"
          "zAkj7I99e8QcYP7DkM")
AUTH = "tBHItJI5svbpez7KI4CCXg"


def _subscriptions(user_id):
    conn = db.get_connection()
    try:
        return conn.execute("SELECT COUNT(*) FROM push_subscriptions WHERE user_id = ?",
                            (user_id,)).fetchone()[0]
    finally:
        conn.close()


def test_disabling_reminders_deletes_the_subscription(grpc_runtime):
    """Seen live: "Could not update task reminders: Service temporarily
    unavailable." The servicer filled a field its response does not have."""
    user_id, _, _, metadata, start_server = grpc_runtime
    stub = start_server(_Client())
    stub.SavePushSubscription(chat_pb2.SavePushSubscriptionRequest(
        endpoint=ENDPOINT, p256dh=P256DH, auth=AUTH), metadata=metadata)
    assert _subscriptions(user_id) == 1

    stub.DeletePushSubscription(
        chat_pb2.DeletePushSubscriptionRequest(endpoint=ENDPOINT), metadata=metadata)

    assert _subscriptions(user_id) == 0
    # Turning off again (another tab, a retry) is not an error.
    stub.DeletePushSubscription(
        chat_pb2.DeletePushSubscriptionRequest(endpoint=ENDPOINT), metadata=metadata)
