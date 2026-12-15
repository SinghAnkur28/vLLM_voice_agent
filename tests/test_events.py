import asyncio

from server.events import AudioIn, EventBus, VideoIn


def test_bus_routes_by_type_keeps_order_and_closes():
    async def main():
        bus = EventBus()
        audio = bus.subscribe(AudioIn, name="a")
        both = bus.subscribe(AudioIn, VideoIn, name="b")
        for i in range(3):
            bus.publish(AudioIn(seq=i, client_ts=0.0, sample0=i * 512, pcm=b"\0\0"))
        bus.publish(VideoIn(seq=0, client_ts=0.0, jpeg=b"x"))
        bus.close()
        got_a = [e.seq async for e in audio]
        got_b = [type(e).__name__ async for e in both]
        return got_a, got_b, bus.published

    got_a, got_b, published = asyncio.run(main())
    assert got_a == [0, 1, 2]
    assert got_b == ["AudioIn", "AudioIn", "AudioIn", "VideoIn"]
    assert published == {"AudioIn": 3, "VideoIn": 1}


def test_full_subscriber_drops_oldest_and_counts():
    async def main():
        bus = EventBus()
        sub = bus.subscribe(VideoIn, name="v", maxsize=2)
        for i in range(5):
            bus.publish(VideoIn(seq=i, client_ts=0.0, jpeg=b""))
        bus.close()
        return [e.seq async for e in sub], sub.dropped

    seqs, dropped = asyncio.run(main())
    assert seqs == [3, 4] and dropped == 3
