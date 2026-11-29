from dataclasses import dataclass
from santlib import exceptions

# Modes
LEARNING = 0
DETECTING = 1

# Responses
SINGLE_RESPONSE = 0
MULTIPLE_RESPONSES = 1

def operating_mode_to_string(operating_mode: int) -> str:
    """Converts integer operating mode to human-readable string.

    Args:
        operating_mode: LEARNING (0) or DETECTING (1).

    Returns:
        String representation ('LEARNING' or 'DETECTING').

    Raises:
        exceptions.InvalidArgumentError: If operating_mode is not recognized.
    """
    if operating_mode == LEARNING:
        return "LEARNING"
    if operating_mode == DETECTING:
        return "DETECTING"
    raise exceptions.InvalidArgumentError(
        f'Mode {operating_mode} not found in compute.operating_mode_to_string'
    )

@dataclass
class SANT_Plugin_Resp:
    status: int = LEARNING
    alert: bool = False
    anomaly_score: float = 0.0
    threshold: float = 0.0
    culprit: str = ""

    def to_dict(self):
        return {
            'status': self.status,
            'alert': self.alert,
            'anomaly_score': self.anomaly_score,
            'threshold': self.threshold,
            'culprit': self.culprit
        }

class SANT_Plugin:
    def __init__(self, name, fields, version):
        self.name = name
        self.fields = fields
        self.version = version
        self.operating_mode = LEARNING

    def get_name(self):
        return self.name
    
    def get_fields(self):
        return self.fields

    def get_version(self):
        return self.version 
    
    def get_operating_mode(self):
        return self.operating_mode

    def set_operating_mode(self, operating_mode):
        if operating_mode in [LEARNING, DETECTING]:
            self.operating_mode = operating_mode
        else:
            raise exceptions.InvalidArgumentError(f'Invalid operating mode: {operating_mode} for plugin {self.name}:{self.version}')



