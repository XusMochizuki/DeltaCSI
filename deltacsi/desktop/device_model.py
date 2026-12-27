from dataclasses import dataclass


@dataclass
class AcqDevice:
    id: int
    port: str
    frame_cnt: int = 0
    lastest_seq: int = -1

    def __repr__(self):
        return self.port

    def take_frame_count(self) -> int:
        tmp = self.frame_cnt
        self.frame_cnt = 0
        return tmp
