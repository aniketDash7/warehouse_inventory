"""
Inventory Engine

Compares detected inventory against expected inventory
and generates discrepancy reports.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class DiscrepancyType(Enum):
    """Types of inventory discrepancies"""
    MISSING = "missing"          # Expected but not found
    OVERSTOCKED = "overstocked"  # More than expected
    CORRECT = "correct"          # Matches expected


@dataclass
class InventoryItem:
    """Single inventory item"""
    sku: str
    location: str
    expected_quantity: int
    actual_quantity: int = 0
    
    @property
    def discrepancy(self) -> int:
        """Calculate discrepancy (actual - expected)"""
        return self.actual_quantity - self.expected_quantity
    
    @property
    def discrepancy_type(self) -> DiscrepancyType:
        """Determine discrepancy type"""
        if self.discrepancy < 0:
            return DiscrepancyType.MISSING
        elif self.discrepancy > 0:
            return DiscrepancyType.OVERSTOCKED
        else:
            return DiscrepancyType.CORRECT
    
    @property
    def accuracy_percentage(self) -> float:
        """Calculate accuracy percentage"""
        if self.expected_quantity == 0:
            return 100.0 if self.actual_quantity == 0 else 0.0
        return min(100.0, (self.actual_quantity / self.expected_quantity) * 100)


@dataclass
class InventoryReport:
    """Complete inventory comparison report"""
    timestamp: datetime
    location: str
    items: List[InventoryItem]
    total_expected: int
    total_actual: int
    
    @property
    def total_discrepancy(self) -> int:
        return self.total_actual - self.total_expected
    
    @property
    def accuracy(self) -> float:
        """Overall accuracy percentage"""
        if self.total_expected == 0:
            return 100.0 if self.total_actual == 0 else 0.0
        return min(100.0, (self.total_actual / self.total_expected) * 100)
    
    @property
    def missing_items(self) -> List[InventoryItem]:
        """Items with negative discrepancy"""
        return [item for item in self.items if item.discrepancy < 0]
    
    @property
    def overstocked_items(self) -> List[InventoryItem]:
        """Items with positive discrepancy"""
        return [item for item in self.items if item.discrepancy > 0]
    
    @property
    def correct_items(self) -> List[InventoryItem]:
        """Items with zero discrepancy"""
        return [item for item in self.items if item.discrepancy == 0]
    
    def to_dict(self) -> Dict:
        """Convert report to dictionary"""
        return {
            'timestamp': self.timestamp.isoformat(),
            'location': self.location,
            'summary': {
                'total_expected': self.total_expected,
                'total_actual': self.total_actual,
                'total_discrepancy': self.total_discrepancy,
                'accuracy': round(self.accuracy, 2),
                'missing_items_count': len(self.missing_items),
                'overstocked_items_count': len(self.overstocked_items),
                'correct_items_count': len(self.correct_items)
            },
            'items': [
                {
                    'sku': item.sku,
                    'location': item.location,
                    'expected': item.expected_quantity,
                    'actual': item.actual_quantity,
                    'discrepancy': item.discrepancy,
                    'type': item.discrepancy_type.value,
                    'accuracy': round(item.accuracy_percentage, 2)
                }
                for item in self.items
            ]
        }


class InventoryEngine:
    """
    Compare detected inventory against expected inventory.
    
    Example:
        engine = InventoryEngine(expected_inventory={'item': 50})
        report = engine.compare(detections, location='Aisle-A')
    """
    
    def __init__(self, expected_inventory: Dict[str, int], location: str = "Warehouse"):
        """
        Initialize inventory engine.
        
        Args:
            expected_inventory: Dict mapping SKU/class name to expected quantity
            location: Location identifier (e.g., "Aisle-A", "Shelf-B1")
        """
        self.expected_inventory = expected_inventory
        self.location = location
        self.history: List[InventoryReport] = []
    
    def compare(
        self,
        detections: List,
        location: Optional[str] = None
    ) -> InventoryReport:
        """
        Compare detections against expected inventory.
        
        Args:
            detections: List of Detection objects from WarehouseDetector
            location: Override default location
            
        Returns:
            InventoryReport with detailed comparison
        """
        loc = location or self.location
        
        # Count detected items by class
        detected_counts = {}
        for det in detections:
            class_name = det.class_name
            detected_counts[class_name] = detected_counts.get(class_name, 0) + 1
        
        # Build inventory items
        items = []
        all_skus = set(self.expected_inventory.keys()) | set(detected_counts.keys())
        
        for sku in all_skus:
            item = InventoryItem(
                sku=sku,
                location=loc,
                expected_quantity=self.expected_inventory.get(sku, 0),
                actual_quantity=detected_counts.get(sku, 0)
            )
            items.append(item)
        
        # Calculate totals
        total_expected = sum(self.expected_inventory.values())
        total_actual = sum(detected_counts.values())
        
        # Create report
        report = InventoryReport(
            timestamp=datetime.now(),
            location=loc,
            items=items,
            total_expected=total_expected,
            total_actual=total_actual
        )
        
        # Store in history
        self.history.append(report)
        
        return report
    
    def get_discrepancies(
        self,
        min_severity: int = 1
    ) -> List[InventoryItem]:
        """
        Get all discrepancies from latest report.
        
        Args:
            min_severity: Minimum absolute discrepancy to include
            
        Returns:
            List of items with discrepancies >= min_severity
        """
        if not self.history:
            return []
        
        latest_report = self.history[-1]
        return [
            item for item in latest_report.items
            if abs(item.discrepancy) >= min_severity
        ]
    
    def update_expected_inventory(self, updates: Dict[str, int]):
        """
        Update expected inventory quantities.
        
        Args:
            updates: Dict mapping SKU to new expected quantity
        """
        self.expected_inventory.update(updates)
    
    def get_history_summary(self) -> List[Dict]:
        """Get summary of all historical reports"""
        return [
            {
                'timestamp': report.timestamp.isoformat(),
                'location': report.location,
                'accuracy': round(report.accuracy, 2),
                'total_discrepancy': report.total_discrepancy
            }
            for report in self.history
        ]


if __name__ == "__main__":
    # Test the inventory engine
    print("Testing InventoryEngine...\n")
    
    # Mock expected inventory
    expected = {
        'item': 50,  # Expecting 50 items
    }
    
    # Mock detections (simulating detector output)
    from collections import namedtuple
    Detection = namedtuple('Detection', ['class_name', 'confidence'])
    
    mock_detections = [
        Detection('item', 0.9) for _ in range(45)  # 5 items missing
    ]
    
    # Run comparison
    engine = InventoryEngine(expected, location="Aisle-A-Shelf-1")
    report = engine.compare(mock_detections)
    
    print(f"Location: {report.location}")
    print(f"Accuracy: {report.accuracy:.1f}%")
    print(f"Total Expected: {report.total_expected}")
    print(f"Total Actual: {report.total_actual}")
    print(f"Discrepancy: {report.total_discrepancy}")
    print(f"\nMissing items: {len(report.missing_items)}")
    print(f"Overstocked items: {len(report.overstocked_items)}")
    print(f"Correct items: {len(report.correct_items)}")
    
    # Get discrepancies
    discrepancies = engine.get_discrepancies()
    print(f"\nDiscrepancies found: {len(discrepancies)}")
    for item in discrepancies:
        print(f"  - {item.sku}: {item.discrepancy:+d} ({item.discrepancy_type.value})")
