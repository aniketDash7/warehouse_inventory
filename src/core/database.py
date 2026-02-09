"""
Database module for inventory tracking.
Uses SQLAlchemy with SQLite for local development.
"""

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from typing import List, Dict, Optional
import json
import os
from dotenv import load_dotenv

load_dotenv()

Base = declarative_base()


class InventorySnapshot(Base):
    """Inventory state at a specific time"""
    __tablename__ = 'inventory_snapshots'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.now)
    sku = Column(String, nullable=False)
    location = Column(String, nullable=False)
    quantity = Column(Integer, nullable=False)
    image_path = Column(String, nullable=True)


class DetectionEvent(Base):
    """Individual detection event"""
    __tablename__ = 'detection_events'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.now)
    image_path = Column(String, nullable=True)
    sku = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    bbox = Column(Text, nullable=False)  # JSON string of [x1,y1,x2,y2]
    location = Column(String, nullable=True)


class Alert(Base):
    """Inventory alerts"""
    __tablename__ = 'alerts'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.now)
    alert_type = Column(String, nullable=False)  # 'low_stock', 'overcrowding', etc.
    sku = Column(String, nullable=True)
    location = Column(String, nullable=True)
    severity = Column(String, default='medium')  # 'low', 'medium', 'high'
    message = Column(Text, nullable=False)
    acknowledged = Column(Integer, default=0)  # 0 = not acknowledged, 1 = acknowledged


class DatabaseManager:
    """Database operations manager"""
    
    def __init__(self, db_url: Optional[str] = None):
        """
        Initialize database connection.
        
        Args:
            db_url: Database URL (defaults to .env DATABASE_URL)
        """
        self.db_url = db_url or os.getenv('DATABASE_URL', 'sqlite:///warehouse.db')
        self.engine = create_engine(self.db_url)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine)
    
    def add_inventory_snapshot(
        self,
        sku: str,
        location: str,
        quantity: int,
        image_path: Optional[str] = None
    ) -> int:
        """Add inventory snapshot"""
        session = self.SessionLocal()
        try:
            snapshot = InventorySnapshot(
                sku=sku,
                location=location,
                quantity=quantity,
                image_path=image_path
            )
            session.add(snapshot)
            session.commit()
            return snapshot.id
        finally:
            session.close()
    
    def add_detection_event(
        self,
        sku: str,
        confidence: float,
        bbox: List[float],
        image_path: Optional[str] = None,
        location: Optional[str] = None
    ) -> int:
        """Add detection event"""
        session = self.SessionLocal()
        try:
            event = DetectionEvent(
                sku=sku,
                confidence=confidence,
                bbox=json.dumps(bbox),
                image_path=image_path,
                location=location
            )
            session.add(event)
            session.commit()
            return event.id
        finally:
            session.close()
    
    def add_alert(
        self,
        alert_type: str,
        message: str,
        sku: Optional[str] = None,
        location: Optional[str] = None,
        severity: str = 'medium'
    ) -> int:
        """Add alert"""
        session = self.SessionLocal()
        try:
            alert = Alert(
                alert_type=alert_type,
                message=message,
                sku=sku,
                location=location,
                severity=severity
            )
            session.add(alert)
            session.commit()
            return alert.id
        finally:
            session.close()
    
    def get_recent_alerts(
        self,
        limit: int = 10,
        acknowledged: bool = False
    ) -> List[Dict]:
        """Get recent alerts"""
        session = self.SessionLocal()
        try:
            query = session.query(Alert)\
                .filter(Alert.acknowledged == (1 if acknowledged else 0))\
                .order_by(Alert.timestamp.desc())\
                .limit(limit)
            
            return [
                {
                    'id': a.id,
                    'timestamp': a.timestamp.isoformat(),
                    'type': a.alert_type,
                    'sku': a.sku,
                    'location': a.location,
                    'severity': a.severity,
                    'message': a.message
                }
                for a in query.all()
            ]
        finally:
            session.close()
    
    def acknowledge_alert(self, alert_id: int):
        """Mark alert as acknowledged"""
        session = self.SessionLocal()
        try:
            alert = session.query(Alert).filter(Alert.id == alert_id).first()
            if alert:
                alert.acknowledged = 1
                session.commit()
        finally:
            session.close()
    
    def get_inventory_history(
        self,
        sku: Optional[str] = None,
        location: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict]:
        """Get inventory history"""
        session = self.SessionLocal()
        try:
            query = session.query(InventorySnapshot)\
                .order_by(InventorySnapshot.timestamp.desc())
            
            if sku:
                query = query.filter(InventorySnapshot.sku == sku)
            if location:
                query = query.filter(InventorySnapshot.location == location)
            
            query = query.limit(limit)
            
            return [
                {
                    'id': s.id,
                    'timestamp': s.timestamp.isoformat(),
                    'sku': s.sku,
                    'location': s.location,
                    'quantity': s.quantity,
                    'image_path': s.image_path
                }
                for s in query.all()
            ]
        finally:
            session.close()


if __name__ == "__main__":
    print("Testing DatabaseManager...")
    
    db = DatabaseManager('sqlite:///test_warehouse.db')
    
    # Add test data
    snapshot_id = db.add_inventory_snapshot(
        sku='item',
        location='Aisle-A',
        quantity=50
    )
    print(f"Added inventory snapshot: {snapshot_id}")
    
    alert_id = db.add_alert(
        alert_type='low_stock',
        message='Low stock detected in Aisle-A',
        sku='item',
        location='Aisle-A',
        severity='high'
    )
    print(f"Added alert: {alert_id}")
    
    # Query data
    alerts = db.get_recent_alerts()
    print(f"\nRecent alerts: {len(alerts)}")
    for alert in alerts:
        print(f"  - {alert['type']}: {alert['message']}")
    
    history = db.get_inventory_history(limit=10)
    print(f"\nInventory history: {len(history)} entries")
    
    print("\nDatabase test complete!")
