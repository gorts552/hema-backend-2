from sqlalchemy import Column, String, Text
from sqlalchemy import Column, Integer, String
from advice import Base

class Advice(Base):
    __tablename__ = "cervical_cancer_dataset"

    Category = Column(String(255), primary_key=True)    # \
    Topic = Column(String(255), primary_key=True)        # / together = unique primary key
    Subcategory = Column(String(255), nullable=True)
    Information = Column(Text)                           # no length limit
    Source_Type = Column(String(255), nullable=True)
    Target_Audience = Column(String(255), nullable=True)

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    age = Column(Integer, nullable=False)
    location = Column(String(255), nullable=False)